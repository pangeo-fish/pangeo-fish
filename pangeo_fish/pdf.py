"""Implements operations for merging probability distributions."""

import warnings

import cf_xarray  # noqa: F401
import more_itertools
import scipy.stats
import xarray as xr
from more_itertools import first

from pangeo_fish.utils import _detect_spatial_dims, normalize

#: Variables that are not emission terms: the masks and bounds of the time steps, and
#: the leaf-set variables of a mixed-level grid (``wet_fraction`` and the water
#: contacts describe the grid, they are never multiplied into the product).
DEFAULT_EXCLUDE = (
    "initial",
    "final",
    "mask",
    "predictor_index",
    "time_bnds",
    "wet_fraction",
    "water_contact_from",
    "water_contact_to",
)


# also try: multivariate_normal, gaussian_kde
def normal(samples, mean, std, *, dims):
    """Evaluate the normal pdf element by element.

    The density of each sample only depends on that sample, so the computation
    works with any dask chunking: a store reopened with its on-disk chunks (for
    example several chunks along ``cells``) does not need rechunking first.

    Parameters
    ----------
    samples : xarray.DataArray
        The samples to compute the pdf from
    mean : float or xarray.DataArray
        The mean of the distribution. Arrays are broadcast by dimension name.
    std : float or xarray.DataArray
        The standard deviation of the distribution. Arrays are broadcast by
        dimension name.
    dims : list of hashable
        The spatial dimensions of ``samples``. They are moved to the end of the
        result, as before.

    Returns
    -------
    pdf : xarray.DataArray
        The computed pdf
    """
    result = xr.apply_ufunc(
        scipy.stats.norm.pdf,
        samples,
        mean,
        std,
        dask="parallelized",
        output_dtypes=[float],
    )
    result = result.transpose(..., *dims)
    return result.rename("pdf").drop_attrs(deep=False)


def fill_missing_water_cells(
    pdf, water, *, weight=None, dry=None, dims, missing_cells="mean"
):
    """Fill the water cells without value with the weighted mean of the valid ones.

    The rule of the mixed-level leaves
    (:func:`pangeo_fish.leaf_terms.temperature_term`, ``missing_leaves``) on a
    one-level grid, where the cells have the same area: at each step where some
    water cell has a value, the water cells without value get the weighted mean of
    the pdf of the valid water cells (weight: the wet fraction, else 1). Land is
    untouched; a step with no valid water cell is untouched (no evidence).

    Parameters
    ----------
    pdf : xarray.DataArray
        Likelihood, NaN where it is missing.
    water : xarray.DataArray of bool
        The water cells.
    weight : xarray.DataArray, optional
        Weight of the cells (wet fraction); default 1.
    dry : xarray.DataArray of bool, optional
        Dry (cell, time) pairs (``H0 + XE <= min_water_depth``). They are not water
        at that step: never filled, and not a gap for ``"drop_step"``.
    dims : list of hashable
        The spatial dimensions.
    missing_cells : {"mean", "nan", "drop_step"}
        ``"mean"`` fills; ``"nan"`` leaves ``pdf`` as it is; ``"drop_step"`` leaves it
        as it is too, but the returned evidence is 0 at the steps with a missing water
        cell.

    Returns
    -------
    pdf : xarray.DataArray
    has : xarray.DataArray of bool
        Evidence of each step (any valid water cell, and no gap with
        ``"drop_step"``), over the dimensions other than ``dims``.
    filled : xarray.DataArray of int
        Number of cells filled at each step (0 unless ``"mean"``).
    """
    if missing_cells not in ("mean", "nan", "drop_step"):
        raise ValueError("missing_cells must be 'mean', 'nan' or 'drop_step'")
    valid = pdf.notnull() & water
    has = valid.any(dims)
    gap = water & pdf.isnull()
    if dry is not None:
        gap = gap & ~dry
    filled = xr.zeros_like(has, dtype=int)
    if missing_cells == "drop_step":
        has = has & ~gap.any(dims)
    elif missing_cells == "mean":
        if weight is None:
            mean = pdf.where(valid).mean(dims)
        else:
            w = weight.fillna(0.0).where(valid, 0.0)
            total = w.sum(dims)
            mean = (pdf.where(valid, 0.0) * w).sum(dims) / total.where(total > 0)
        partial = gap & has & mean.notnull()
        pdf = xr.where(partial, mean, pdf).transpose(*pdf.dims)
        filled = partial.sum(dims)
    # the flags describe the steps, not the cells: they must not carry the
    # attributes of ``water`` (or of ``pdf``) that the operations above merged in
    return pdf, has.drop_attrs(deep=False), filled.astype(int).drop_attrs(deep=False)


def count_never_valid(pdf, water, *, dry=None, dims, time="time"):
    """Number of water cells without value at any step (dry pairs excluded).

    Such a cell is a gap of the model coverage, not a missing step: the fill gives
    it the mean at every step, which hides it.
    """
    seen = pdf.notnull().any(time)
    never = water & ~seen
    if dry is not None:
        never = never & ~dry.all(time)
    return never.sum(dims)


# The evidence flag of a term is ``has_<term>``, except for two terms whose flag has
# a more telling name: the temperature term ``pdf`` (``has_pdf_temperature``) and
# the acoustic term ``acoustic`` (``has_pdf_acoustic``). The variable of the acoustic
# term is called ``acoustic``; only its flag is called ``has_pdf_acoustic``.
_FLAG_NAMES = {"pdf": "has_pdf_temperature", "acoustic": "has_pdf_acoustic"}


def _flag_name(name):
    """Name of the evidence flag of the term ``name``."""
    return _FLAG_NAMES.get(name, f"has_{name}")


def _use_name(name):
    """Name of the optional usage variable of the term ``name``: ``has_X`` -> ``use_X``."""
    return "use_" + _flag_name(name)[len("has_") :]


def _is_flag(name):
    """Evidence flags (``has_*``) and usage variables (``use_*``) are never terms."""
    return str(name).startswith(("has_", "use_"))


#: The names of the terms of a run: never stored only, whatever their attributes.
_TERM_NAMES = frozenset(
    ("pdf", "acoustic", "pdf_temperature", "pdf_bathy", "pdf_acoustic")
    + ("pdf_light", "pdf_tide")
)


def is_stored_only(name, term=None):
    """Whether the variable ``name`` (``term``) is stored next to the terms but never combined.

    Decided by the attribute ``stored_only`` (set by
    :py:func:`pangeo_fish.runstore.write_tide_variant` on ``pdf_tide_<method>``),
    never for the names of the terms themselves.
    """
    if str(name) in _TERM_NAMES:
        return False
    return term is not None and bool(term.attrs.get("stored_only", False))


def _usable_mask(raw, term, mask_var):
    """Boolean ocean mask of ``term`` (cells where a value is expected).

    Returns ``None`` when ``raw`` has no usable mask, e.g. when the mask is a
    placeholder without the spatial dimensions of ``term``.
    """
    if mask_var not in raw.variables:
        return None
    mask = raw[mask_var]
    spatial = [d for d in term.dims if d != "time"]
    if "time" in mask.dims or not mask.dims or not set(mask.dims) <= set(spatial):
        return None
    return (mask.fillna(0) > 0) if mask.dtype.kind == "f" else mask.astype(bool)


def neutralize_missing_terms(
    raw,
    exclude=DEFAULT_EXCLUDE,
    *,
    mask_var="mask",
    infer=True,
    infer_exclude=("acoustic",),
    sparse_terms=("acoustic", "pdf_tide"),
    max_missing_fraction=0.5,
    keep_inferred_flags=False,
):
    """Give the time steps without evidence a neutral (constant) factor.

    Each emission term (every data variable not in ``exclude``) is looked at on
    its own, before the terms are multiplied. A time step *without evidence* for a
    term gets the constant ``1.0`` on the ocean cells, so that after the product
    and the normalisation that term neither favours nor penalises any cell. Land
    (cells outside ``mask``) is left untouched.

    The evidence of a term comes from the producer of the term: a time coordinate
    (or variable) named ``has_<term>`` (1 = the time step carries evidence), except
    for the temperature term ``pdf`` (``has_pdf_temperature``) and the acoustic term
    ``acoustic`` (``has_pdf_acoustic``). Without a flag, and when ``infer`` is true,
    a time step has no evidence when the term is NaN on every ocean cell. Terms in
    ``infer_exclude`` (by default ``"acoustic"``) are never inferred: for them an
    all-NaN time step is a contradiction (e.g. a detection by a receiver without any
    grid cell in range), not a missing day.

    A segment that does not use a term (a behaviour segment without tide, say) is not
    "no data": it is written as an optional time coordinate (or variable)
    ``use_<X>`` for the flag ``has_<X>`` (``use_pdf_temperature``, ``use_pdf_tide``,
    ``use_pdf_acoustic``, ...; 0 = not used, missing = 1). The effective evidence is
    ``has * use``, and the steps with ``use`` 0 are never counted by
    ``max_missing_fraction``.

    Parameters
    ----------
    raw : xarray.Dataset
        The emission terms, with a ``time`` dimension.
    exclude : sequence of str
        Variables that are not terms (``initial``, ``final``, ``mask``, ``predictor_index``, ``time_bnds``).
    mask_var : str, default: "mask"
        Ocean mask, with the spatial dimensions of the terms. A mask without
        them (placeholder) is ignored: every cell counts as ocean.
    infer : bool, default: True
        Infer the evidence from NaN when a term has no ``has_<term>`` flag.
        This reads the term once to get a boolean per time step.
    infer_exclude : sequence of str
        Terms whose evidence is never inferred from NaN.
    sparse_terms : sequence of str, default: ("acoustic", "pdf_tide")
        Terms that normally have evidence on few time steps only (acoustic
        detections with ``nondetections="ignore"``, days with a tidal window). Their ``has_<term>`` flag is
        trusted: they are neutralised without a warning and are exempt from
        ``max_missing_fraction``. Not trusted blindly, though: a flag that is
        undefined (NaN, e.g. after joining a term with another time axis) counts
        as missing for ``max_missing_fraction`` and warns, and a term without
        evidence at any time step warns.
    max_missing_fraction : float, default: 0.5
        Raise a ``ValueError`` when more than this fraction of the time steps of a
        term (other than ``sparse_terms``) has no evidence, from its flag or inferred
        from NaN: a term that is missing almost everywhere is most likely misaligned
        in time, not missing on a few days. Steps that the segments switch off with
        ``use_<term>`` = 0 are not counted. ``sparse_terms`` are exempt.
    keep_inferred_flags : bool, default: False
        Also return the flags that were inferred from NaN as ``has_<term>``
        coordinates. They are off by default: an inferred flag is a function of the
        data of the moment, so saving it next to the terms (e.g. in a run store)
        leaves a stale flag behind when the term is computed again, and a later
        call would read it as written by the producer.

    Returns
    -------
    xarray.Dataset
        ``raw`` with the neutralised terms. The flags written by the producers
        (``has_<term>``, 1 = evidence, 0 = neutralised) are left as they are; the
        flags inferred from NaN are not added, unless ``keep_inferred_flags``.

    Raises
    ------
    ValueError
        When a term is missing at more than ``max_missing_fraction`` of the time
        steps (not counting those it is switched off at): that looks like a
        misalignment, not like missing data. Also when the flag of a sparse term
        (``sparse_terms``) is undefined (NaN) at more than that fraction.

    Warns
    -----
    UserWarning
        With the number of neutralised time steps for each term, and when the terms
        never have evidence at the same time step (their time axes do not overlap: a
        sparse term counts wherever its flag is defined). This warning does not stop
        the computation, but the checks above usually do: terms on shifted time axes
        are each missing at about half of the time steps or more, so they pass only
        when no term is missing at more than ``max_missing_fraction`` of them.
        Otherwise each term is neutralised where it has no evidence.
    """
    exclude = set(more_itertools.always_iterable(exclude))
    sparse_terms = set(more_itertools.always_iterable(sparse_terms))

    # 1. the evidence of each term, before anything is changed or reported
    info = {}
    for name in list(raw.data_vars):
        term = raw[name]
        if (
            name in exclude
            or _is_flag(name)
            or is_stored_only(name, term)
            or "time" not in term.dims
        ):
            continue

        flag_name = _flag_name(name)
        spatial = [d for d in term.dims if d != "time"]
        mask = _usable_mask(raw, term, mask_var)
        from_producer = flag_name in raw.variables
        if from_producer:
            flag = raw[flag_name]
            if flag.dims != ("time",):
                raise ValueError(f"{flag_name} must only have the time dimension")
            flag = flag.compute()  # once: the flag may be lazy
            unaligned = flag.isnull()
            has = flag.fillna(0) > 0
        elif infer and name not in infer_exclude:
            valid = term.notnull() if mask is None else term.where(mask).notnull()
            has = valid.any(dim=spatial).compute()
            unaligned = None
        elif _use_name(name) in raw.variables:
            # a term that is never inferred (acoustic) without a flag still honours the
            # segments: it has evidence wherever the segments do not switch it off
            has = xr.ones_like(raw["time"], dtype=bool)
            unaligned = None
        else:
            continue
        # ``use_<X>`` (optional, on time): 0 = the segment does not use this term. Such
        # a step is neutral whatever the evidence is, and is never counted as missing
        # data. Effective evidence = has * use (use missing: 1).
        use_name = _use_name(name)
        if use_name in raw.variables:
            use = raw[use_name]
            if use.dims != ("time",):
                raise ValueError(f"{use_name} must only have the time dimension")
            used = (use.compute().fillna(1) > 0).astype(bool)
        else:
            used = xr.ones_like(has, dtype=bool)
        counted = ~has & used  # missing data: the steps the segments do not switch off
        unaligned_counted = None if unaligned is None else (unaligned & used)
        has = has & used
        sparse = name in sparse_terms
        # a sparse term is combinable wherever its flag is defined, the others
        # wherever they have evidence
        combinable = (~unaligned | ~used) if (sparse and from_producer) else has
        info[name] = (
            term,
            mask,
            from_producer,
            sparse,
            has,
            unaligned_counted,
            combinable,
            flag_name,
            counted,
        )

    # 2. terms that never meet in time are misaligned, not missing
    if len(info) > 1:
        together = xr.concat([v[6] for v in info.values()], dim="term").all("term")
        if not bool(together.any()):
            warnings.warn(
                f"neutralize_missing_terms: the terms {sorted(info)} never have "
                "evidence at the same time step: their time axes do not overlap. "
                "Check that they were computed for the same time steps.",
                UserWarning,
                stacklevel=2,
            )

    # 3. neutralise, with a warning for what is not expected
    out = raw
    for name, entry in info.items():
        term, mask, from_producer, sparse, has, unaligned, _, flag_name, counted = entry
        n_missing = int((~has).sum())  # neutralised
        n_counted = int(counted.sum())  # missing data: not switched off by ``use_``
        n_time = has.sizes["time"]
        if sparse and from_producer:
            # A sparse term is trusted when the producer says "no evidence", not when
            # the flag is unknown (NaN, e.g. after a join with another time axis)
            # or when there is no evidence anywhere.
            n_unaligned = int(unaligned.sum())
            if n_unaligned > max_missing_fraction * n_time:
                raise ValueError(
                    f"'{flag_name}' is undefined at {n_unaligned} of {n_time} time "
                    f"steps (more than max_missing_fraction={max_missing_fraction}). "
                    f"Check that the time axis of '{name}' matches the one of the "
                    "other terms."
                )
            if n_unaligned:
                warnings.warn(
                    f"neutralize_missing_terms: '{flag_name}' is undefined at "
                    f"{n_unaligned} of {n_time} time steps, which are treated as "
                    f"without evidence. Check the time axis of '{name}'.",
                    UserWarning,
                    stacklevel=2,
                )
            if n_counted == n_time:
                warnings.warn(
                    f"neutralize_missing_terms: '{name}' has no evidence at any of "
                    f"the {n_time} time steps, so it has no effect. Check that its "
                    "data (detections, receivers, tidal windows) are the ones of "
                    "this tag.",
                    UserWarning,
                    stacklevel=2,
                )
        if n_missing:
            if not sparse and n_counted > max_missing_fraction * n_time:
                raise ValueError(
                    f"'{name}' has no evidence at {n_counted} of {n_time} time steps "
                    f"(more than max_missing_fraction={max_missing_fraction}). Check "
                    "that its time axis matches the one of the other terms (steps "
                    f"the segments do not use are not counted: '{_use_name(name)}')."
                )
            if not sparse and n_counted:
                warnings.warn(
                    f"neutralize_missing_terms: '{name}' has no evidence at "
                    f"{n_counted} of {n_time} time steps. They get a constant factor "
                    "on the ocean cells: this term has no effect there.",
                    UserWarning,
                    stacklevel=2,
                )
            keep = has if mask is None else (has | ~mask)
            out = out.assign({name: term.where(keep, 1.0)})
        # the flags of the producers are left exactly as they are (an undefined
        # flag stays undefined, so a second call still sees the misalignment)
        if not from_producer and keep_inferred_flags:
            out = out.assign_coords({flag_name: has.astype(int)})
            out[flag_name].attrs["source"] = "inferred"

    return out


def _check_contradictions(pdf, raw, terms, spatial_dims, mask_var, on_contradiction):
    """Report the time steps whose product has no mass although all terms had evidence."""
    mask = _usable_mask(raw, pdf, mask_var)
    valid = pdf if mask is None else pdf.where(mask)
    empty = ((valid.fillna(0) <= 0).all(dim=spatial_dims)).compute()
    n_empty = int(empty.sum())
    if not n_empty:
        return
    culprits = []
    for name in terms:
        term = raw[name]
        term = term if mask is None else term.where(mask)
        zero = ((term.fillna(0) <= 0).all(dim=spatial_dims) & empty).compute()
        if int(zero.sum()):
            culprits.append(f"{name} ({int(zero.sum())})")
    message = (
        f"combine_emission_pdf: the product has no mass on the ocean cells at "
        f"{n_empty} of {empty.sizes['time']} time steps although every term has "
        "evidence there (contradictory terms, or a term that is zero or NaN "
        "everywhere). Terms that are zero or NaN everywhere on those time steps: "
        f"{', '.join(culprits) or 'none (no single term is empty)'}."
    )
    if on_contradiction == "error":
        raise ValueError(message)
    warnings.warn(message, UserWarning, stacklevel=3)


def combine_emission_pdf(
    raw,
    exclude=DEFAULT_EXCLUDE,
    missing="neutral",
    on_contradiction="warn",
):
    """Multiply the emission terms and normalise the product at each time step.

    Parameters
    ----------
    raw : xarray.Dataset
        The emission terms (data variables not in ``exclude``).
    exclude : sequence of str
        Variables that are not terms (default :data:`DEFAULT_EXCLUDE`: ``initial``, ``final``, ``mask``, ``predictor_index``, ``time_bnds``, and the leaf-set variables ``wet_fraction``, ``water_contact_from``, ``water_contact_to``: the index of a behaviour, the bounds of the time steps and the description of a mixed-level grid are never multiplied in, and are carried through).
    missing : {"neutral", "keep"}, default: "neutral"
        What to do with a time step without evidence for a term. ``"neutral"``
        gives it a constant factor first, see :func:`neutralize_missing_terms`, and
        then checks the product (below). ``"keep"`` is the historical behaviour (a
        NaN term makes the whole product NaN there).
    on_contradiction : {"warn", "error"}, default: "warn"
        With ``missing="neutral"``: what to do with the time steps whose product has
        no mass on the ocean cells although every term had evidence (the terms
        contradict each other). They are left as they are; the message lists the
        terms that are zero or NaN everywhere on those time steps.

    Returns
    -------
    xarray.Dataset
        The variables in ``exclude`` and the normalised product ``pdf_normalized``.
        The product carries no ``has_*`` flag: the flags describe single terms, not
        their product, so they are dropped (a later ``combine_emission_pdf`` of the
        product with another term infers the evidence of the product itself).

    Notes
    -----
    A data variable whose name starts with ``has_`` or ``use_`` (for example
    ``has_pdf_tide`` of the tide term, or an evidence flag stored as a variable) is
    never a term, whatever ``missing`` is: it is not multiplied in. Before, it was
    multiplied in like any other data variable.

    ``missing="keep"`` is the old behaviour for every term except the tide: the tide
    merge (:func:`pangeo_fish.tide.merge_tide_with_total`) no longer fills the days
    without tide evidence with ``1 / n_cells`` and leaves them NaN, which ``"keep"``
    keeps (NaN product). Likewise, cells outside ``mask`` (land) of such a day stay
    NaN; ``"neutral"`` only fills the cells of ``mask`` (the standard pipeline sets
    land to NaN when regridding, so it is unaffected).
    """
    if missing not in ("keep", "neutral"):
        raise ValueError("missing must be 'keep' or 'neutral'")
    if on_contradiction not in ("warn", "error"):
        raise ValueError("on_contradiction must be 'warn' or 'error'")
    exclude = [n for n in more_itertools.always_iterable(exclude) if n in raw.variables]

    if missing == "neutral":
        raw = neutralize_missing_terms(raw, exclude=exclude)
    elif any(str(v).startswith("use_") for v in raw.variables):
        warnings.warn(
            "combine_emission_pdf: the use_<term> variables (the terms the segments do"
            " not use) are ignored with missing='keep'; use missing='neutral'.",
            UserWarning,
            stacklevel=2,
        )
    to_combine = [
        name
        for name in raw.data_vars
        if name not in exclude
        and not _is_flag(name)
        and not is_stored_only(name, raw[name])
    ]
    if len(to_combine) == 1:
        pdf = raw[first(to_combine)].rename("pdf")
    else:
        pdf = (
            raw[to_combine]
            .to_dataarray(dim="pdf")
            .prod(dim="pdf", skipna=False)
            .rename("pdf")
        )

    if "final" in raw:
        if len(to_combine) == 1:
            # a single term is a view of the input, which the assignment below
            # must not change (with several terms the product is already new)
            pdf = pdf.copy(deep=True)
        pdf[{"time": -1}] = pdf[{"time": -1}] * raw["final"]

    spatial_dims = _detect_spatial_dims(raw)
    if missing == "neutral":
        _check_contradictions(
            pdf, raw, to_combine, spatial_dims, "mask", on_contradiction
        )
    # the product is not any one of its terms: it does not keep the attributes of
    # the (single) term it was taken from
    normalized = (
        pdf.pipe(normalize, spatial_dims)
        .rename("pdf_normalized")
        .drop_attrs(deep=False)
    )
    # The product describes all its terms at once: the evidence flags of the terms
    # (``has_<term>``, whatever their names) do not describe it. Carried along, they
    # would be read as the flags of the product, e.g. a ``has_pdf_temperature`` of the
    # temperature alone would neutralise the whole product in a later combine.
    normalized = normalized.drop_vars([c for c in normalized.coords if _is_flag(c)])
    # ``compat`` explicit: the current behaviour (overlapping coordinates must agree),
    # without the FutureWarning of xarray about its future default
    merged = xr.merge([raw[exclude], normalized], compat="no_conflicts")
    # selecting variables of ``raw`` brings its coordinates along, the flags of the
    # terms among them (``has_*``, ``use_*``)
    return merged.drop_vars([c for c in merged.variables if _is_flag(c)])
