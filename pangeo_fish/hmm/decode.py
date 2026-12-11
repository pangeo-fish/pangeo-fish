import itertools
import logging

import dask
import dask.array as da
import healpix_geo.nested as hgn
import numba
import numpy as np
import xarray as xr
from scipy.special import logsumexp

from pangeo_fish.dggs import resolve_ellipsoid
from pangeo_fish.distributions import gaussian_kernel
from pangeo_fish.lengths import KmLength, lengths_to_km

logger = logging.getLogger(__name__)


def mean_track(X, coords=["latitude", "longitude"]):
    probabilities = X["states"]
    dims = list(
        set(itertools.chain.from_iterable(probabilities[name].dims for name in coords))
    )
    grid = probabilities.reset_coords(coords).get(coords)
    return grid.weighted(probabilities).mean(dim=dims)


def modal_track(X, coords=["latitude", "longitude"]):
    probabilities = X["states"].drop_vars("cell_ids")
    dims = list(
        set(itertools.chain.from_iterable(probabilities[name].dims for name in coords))
    )
    (indices,) = dask.compute(probabilities.argmax(dim=dims))

    return xr.Dataset(
        {name: probabilities[name][indices] for name in coords}
    ).reset_coords(coords)


@numba.njit
def kernel_overlap(pos, shape, kernel_shape):
    px, py = pos
    xmax, ymax = shape
    kx, ky = kernel_shape

    a_xmin = max(px - kx // 2, 0)
    a_xmax = min(px + kx // 2 + 1, xmax)
    a_ymin = max(py - ky // 2, 0)
    a_ymax = min(py + ky // 2 + 1, ymax)

    k_xmin = max(0 - px + kx // 2, 0)
    k_xmax = min(xmax - px + kx // 2, kx)
    k_ymin = max(0 - py + ky // 2, 0)
    k_ymax = min(ymax - py + ky // 2, kx)

    return ((a_xmin, a_xmax), (a_ymin, a_ymax)), ((k_xmin, k_xmax), (k_ymin, k_ymax))


@numba.njit
def kernel_state_metric(previous_state_metric, previous_positions, pdf, kernel):
    possible_positions = previous_state_metric != -np.inf

    # output arrays
    state_metric = np.full_like(previous_state_metric, fill_value=-np.inf)
    positions = np.full_like(previous_positions, fill_value=-1)

    # actual processing
    nx, ny = pdf.shape
    for x in range(nx):
        for y in range(ny):
            # skip if unreachable
            if not possible_positions[x, y]:
                continue

            # compute overlap
            (ax, ay), (kx, ky) = kernel_overlap((x, y), pdf.shape, kernel.shape)

            # current branch metric
            branch_metric = (
                pdf[ax[0] : ax[1], ay[0] : ay[1]] + kernel[kx[0] : kx[1], ky[0] : ky[1]]
            )

            # current state metric
            new_state_metric = branch_metric + previous_state_metric[x, y]

            # write the result
            region = state_metric[ax[0] : ax[1], ay[0] : ay[1]]

            mask = new_state_metric > region

            state_metric[ax[0] : ax[1], ay[0] : ay[1]] = np.where(
                mask, new_state_metric, region
            )
            positions[ax[0] : ax[1], ay[0] : ay[1]] = np.where(
                mask, x * ny + y, positions[ax[0] : ax[1], ay[0] : ay[1]]
            )

    return state_metric, positions


def viterbi(emission, sigma):
    """
    Parameters
    ----------
    emission : xarray.Dataset
        The emission probability dataset containing land mask and initial
        probabilities and the pdf.
    sigma : float
        The coefficient of diffusion in pixel

    Returns
    -------
    state_metrics : xarray.DataArray
        The evolution of state metrics over time
    positions : xarray.DataArray
        The integer positions of the tracks
        TODO: translate this to label space without computing
    """

    def apply_kernel_state_metric(
        pdf, previous_state_metric, previous_branches, kernel
    ):
        if isinstance(pdf, da.Array):
            return da.apply_gufunc(
                kernel_state_metric,
                "(x,y),(x,y),(x,y),(n,m)->(x,y),(x,y)",
                previous_state_metric,
                previous_branches,
                pdf,
                kernel,
                output_dtypes=[float, int],
            )
        else:
            return kernel_state_metric(
                previous_state_metric, previous_branches, pdf, kernel
            )

    def decode_most_probable_track(pdf, sigma, ocean_mask):
        kernel = gaussian_kernel(np.full(shape=(2,), fill_value=sigma))

        [pos0] = dask.compute(np.argmax(pdf[0, ...]))

        # all in log space
        state_metrics_ = [pdf[0, ...]]

        initial_branches = np.where(pdf[0, ...] != -np.inf, pos0, -1)
        branches_ = [initial_branches]

        for index in range(1, pdf.shape[0]):
            state_metric, positions = apply_kernel_state_metric(
                pdf[index, ...],
                state_metrics_[index - 1],
                branches_[index - 1],
                np.log(kernel),
            )

            state_metrics_.append(np.where(ocean_mask, state_metric, -np.inf))
            branches_.append(np.where(ocean_mask, positions, -1))

        state_metrics = np.stack(state_metrics_, axis=0)
        branches = np.stack(branches_, axis=0)

        reshaped_branches = branches.reshape(branches.shape[0], -1)

        most_likely_position = np.argmax(state_metrics[-1, ...])

        positions = [most_likely_position]
        for index in range(1, state_metrics.shape[0]):
            branch_index = reshaped_branches.shape[0] - index
            positions.append(reshaped_branches[branch_index, positions[index - 1]])

        return state_metrics, np.stack(positions[::-1])

    pdf = emission["pdf"].copy()
    pdf[{"time": 0}] = emission.initial

    state_metrics, positions = xr.apply_ufunc(
        decode_most_probable_track,
        np.log(pdf.fillna(0)),
        sigma,
        emission.mask,
        input_core_dims=[("x", "y"), (), ("x", "y")],
        output_core_dims=[("x", "y"), ()],
        dask="allowed",
    )

    coords = emission[["longitude", "latitude"]].stack(z=["x", "y"])
    track = coords.isel(z=positions, drop=True)

    return track.drop_vars(["cell_ids", "z", "x", "y"])


@numba.njit
def _propagate_timestep(M, kernel, emission, Tprevx, Tprevy):
    row, col = M.shape
    ks = kernel.shape[0]

    Mtemp = np.full((row, col), fill_value=-np.inf)
    Ttempx = np.full((row, col), fill_value=-1, dtype="int16")
    Ttempy = np.full((row, col), fill_value=-1, dtype="int16")

    for x in range(col):
        for y in range(row):
            if M[y, x] == -np.inf:
                continue

            kminlat = max(ks // 2 - y, 0)
            kmaxlat = min((ks - 1) - (y + ks // 2 - (row - 1)), ks - 1)
            kminlong = max(ks // 2 - x, 0)
            kmaxlong = min((ks - 1) - (x + ks // 2 - (col - 1)), ks - 1)

            mminlat = max(y - ks // 2, 0)
            mmaxlat = min(y + ks // 2, row - 1)
            mminlong = max(x - ks // 2, 0)
            mmaxlong = min(x + ks // 2, col - 1)

            B = (
                emission[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1]
                + kernel[kminlat : kmaxlat + 1, kminlong : kmaxlong + 1]
            )

            Msub = B + M[y, x]

            Mupdate = Mtemp[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1]
            Txupdate = Ttempx[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1]
            Tyupdate = Ttempy[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1]

            update = Msub > Mupdate

            Mtemp[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1] = np.where(
                update, Msub, Mupdate
            )
            Ttempx[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1] = np.where(
                update, x, Txupdate
            )
            Ttempy[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1] = np.where(
                update, y, Tyupdate
            )

    return Mtemp, Ttempx, Ttempy


@numba.njit
def _reorder_track(Tprevx, Tprevy, Ttempx, Ttempy, index, M):
    row, col = M.shape

    Tx = np.full_like(Tprevx, fill_value=-1)
    Ty = np.full_like(Tprevy, fill_value=-1)

    for x in range(col):
        for y in range(row):
            if M[y, x] == -np.inf:
                continue

            Tx[y, x, :index] = Tprevx[Ttempy[y, x], Ttempx[y, x], :index]
            Ty[y, x, :index] = Tprevy[Ttempy[y, x], Ttempx[y, x], :index]
            Tx[y, x, index] = x
            Ty[y, x, index] = y

    return Tx, Ty


def _viterbi(emission, land_mask, sigma):
    kernel = np.log(gaussian_kernel(np.array([sigma, sigma]), type="discrete"))
    emission_ = np.log(emission)

    M = dask.compute(emission_[0, ...])[0]

    pos0 = np.argmax(M)
    y0, x0 = np.unravel_index(pos0, M.shape)

    Tprevx = np.full(M.shape + emission_.shape[:1], fill_value=-1, dtype="int16")
    Tprevx[y0, x0, 0] = x0
    Tprevy = np.full(M.shape + emission_.shape[:1], fill_value=-1, dtype="int16")
    Tprevy[y0, x0, 0] = y0

    for index in range(1, emission_.shape[0]):
        pdf = dask.compute(emission_[index, ...])[0]

        Mtemp, Ttempx, Ttempy = _propagate_timestep(M, kernel, pdf, Tprevx, Tprevy)
        Mtemp[land_mask] = -np.inf

        Tx, Ty = _reorder_track(Tprevx, Tprevy, Ttempx, Ttempy, index, Mtemp)

        M = Mtemp
        Tprevx = Tx
        Tprevy = Ty

    reshaped_M = np.reshape(M, -1)
    reshaped_x = np.reshape(Tprevx, (-1, emission.shape[0]))
    reshaped_y = np.reshape(Tprevy, (-1, emission.shape[0]))

    pos = np.argmax(reshaped_M)
    y, x = reshaped_y[pos, :], reshaped_x[pos, :]

    return y, x


def viterbi2(emission, sigma):
    pdf = emission["pdf"].copy()
    pdf[{"time": 0}] = emission.initial

    # different order for x and y, so we need to swap it
    x, y = xr.apply_ufunc(
        _viterbi,
        pdf.fillna(0),
        np.logical_not(emission.mask),  # ocean mask → land mask
        input_core_dims=[("x", "y"), ("x", "y")],
        output_core_dims=[(), ()],
        kwargs={"sigma": sigma},
        dask="allowed",
    )

    return (
        emission[["time", "latitude", "longitude"]].isel(x=x, y=y).drop_vars("cell_ids")
    )


### Healpix viterbi try ###


def _geodesic_distances(cell_ids, disk, level, ellipsoid="WGS84"):
    """
    Geodesic distances (metres) between each cell centre and its neighbourhood.

    Computed by ``healpix_geo.nested.geodesic_distances`` on ``ellipsoid``.

    Parameters
    ----------
    cell_ids : numpy.ndarray of uint64, shape (n,)
        Source cell indexes at depth `level`.
    disk : numpy.ndarray of int64, shape (n, M)
        Neighbourhood of each source cell, as returned by `kth_neighbourhood`.
        Entries equal to -1 are padding.
    level : int
        HEALPix depth of the cells.
    ellipsoid : str, default "WGS84"
        Reference ellipsoid.

    Returns
    -------
    numpy.ndarray of float, shape (n, M)
        Distances in metres, NaN where `disk` is padding.
    """
    return np.asarray(
        hgn.geodesic_distances(
            np.asarray(cell_ids, dtype=np.uint64),
            np.asarray(disk, dtype=np.int64),
            level,
            ellipsoid=ellipsoid,
        )
    )


def _smallest_step_m(cell_ids, level, ellipsoid):
    """The smallest geodesic distance (m) between a cell centre and a neighbour."""
    ring = np.asarray(
        hgn.kth_neighbourhood(
            np.asarray(cell_ids, dtype=np.uint64), level, 1, num_threads=0
        ),
        dtype=np.int64,
    )
    d = _geodesic_distances(cell_ids, ring, level, ellipsoid)
    d = np.where(d > 0, d, np.nan)
    return float(np.nanmin(d))


def _as_sequence(sigmas):
    if hasattr(sigmas, "units") or isinstance(sigmas, (list, tuple)):
        return sigmas
    return np.atleast_1d(sigmas)


# Largest number of (cell, candidate) pairs handled at once when the transition
# tables are built: about 130 MB per temporary array, about ten of them.
_TRANSITION_BLOCK_PAIRS = 1 << 24


def build_transitions_csr(
    cell_ids, level, sigmas, truncate=4.0, ellipsoid="WGS84", max_pairs=None
):
    """
    Neighbours and log-transition weights for each sigma, as CSR arrays.

    Distances between cell centres are geodesic distances on ``ellipsoid`` in metres
    (``healpix_geo.nested.geodesic_distances``), the unit of sigma: no Earth radius
    is involved.

    Pass the ellipsoid of the input cell IDs. For IDs from a legacy spherical
    grid, pass ``ellipsoid="sphere"``.

    The candidate cells of each source are the disk of a number of rings chosen from
    the smallest spacing between neighbouring centres; weights are kept for the
    cells within ``truncate * sigma``.  The disk is not guaranteed to hold all of
    them, near base-face boundaries in particular: on the shad A19845 grid (level
    11) it misses 3.5 % of the entries of the 4 sigma ball at sigma = 5 cells (12.6
    % with the nominal cell size of earlier versions).  The rows are normalised
    over the cells found.  TODO: issue #342 (a table from the rows of
    ``healpix_analyse.gaussian_filter_operator``).

    The cells are handled in blocks, so that the candidate disks (``(2 * rings +
    1) ** 2`` cells per cell, most of them outside the radius or the domain) never
    exist for the whole grid at once. The memory needed is that of the result, 8
    bytes per kept pair, plus about 12 bytes per kept pair while it is assembled.

    Parameters
    ----------
    cell_ids : array-like of int, shape (n,)
        HEALPix cell ids of the domain.
    level : int
        Refinement level of the cells.
    sigmas : sequence of float or pint.Quantity
        Standard deviations in km per time step.
    truncate : float, default 4.0
        Truncation radius in units of sigma.
    ellipsoid : ellipsoid-like, default "WGS84"
        Reference ellipsoid of the cell ids.
    max_pairs : int, optional
        Largest number of (cell, candidate) pairs handled at once. By default
        about 17 million; the result does not depend on it.

    Returns
    -------
    tuple of (row_offsets, columns, log_weights), one per sigma
        ``columns[row_offsets[i]:row_offsets[i + 1]]`` (int32) are the local indices
        (0..n-1) of the predecessors j of cell i, in the order of its disk, and
        ``log_weights`` (float32) the matching log P(i | j). ``row_offsets`` is
        int64 of length n + 1.

    Notes
    -----
    Pull convention: for each destination i, we list its predecessors j.
    P(i | j) = exp(w(i, j)) / Z_j, where Z_j sums over the whole disk of j,
    including cells outside the domain. This matches the normalisation used
    by Gaussian1DHealpix, where mass leaving the domain is not renormalised.
    """
    if ellipsoid is None:
        ellipsoid = "WGS84"
    if max_pairs is None:
        max_pairs = _TRANSITION_BLOCK_PAIRS
    if max_pairs < 1:
        raise ValueError(f"max_pairs must be at least 1, got {max_pairs}")

    cell_ids = np.asarray(cell_ids, dtype=np.uint64)
    n = cell_ids.size

    # sorted lookup table, to map a HEALPix index to a local index
    order = np.argsort(cell_ids)
    sorted_ids = cell_ids[order]

    # Number of rings of the candidate disk, from the smallest distance (m) between
    # neighbouring centres.  This does NOT guarantee that the disk holds every cell
    # within ``truncate * sigma``: the rings are distorted near base-face
    # boundaries and some cells inside the radius lie in a further ring.  Measured
    # on the shad A19845 grid (level 11, 6467 cells) against brute-force geodesic
    # distances, the disk misses 3.5 % of the entries of the 4 sigma ball at
    # sigma = 5 cells (the former code, with the nominal cell size, 12.6 %).
    # TODO: build the transition table from the rows of
    # ``healpix_analyse.gaussian_filter_operator`` instead (issue #342, separate PR).
    pix_size = _smallest_step_m(cell_ids, level, ellipsoid)

    tables = []

    # km: numbers or pint lengths; a bare number below 0.1 km (radians?) is refused
    sigmas_km = lengths_to_km(_as_sequence(sigmas))
    for sigma_km in sigmas_km:
        sigma = float(sigma_km) * 1000.0  # metres from here
        radius = truncate * sigma
        # kth_neighbourhood(ring=k) returns the disk of k rings of cells
        rings = int(np.ceil(radius / pix_size)) + 1
        candidates = (2 * rings + 1) ** 2
        block = max(1, int(max_pairs) // candidates)

        counts = np.zeros(n, dtype=np.int64)
        logZ = np.empty(n, dtype=np.float64)
        column_parts, weight_parts = [], []
        for start in range(0, n, block):
            rows = slice(start, min(start + block, n))

            # full disk around each cell of the block, shape (m, M), -1 is padding
            disk = np.asarray(
                hgn.kth_neighbourhood(cell_ids[rows], level, rings, num_threads=0),
                dtype=np.int64,
            )
            valid_hp = disk >= 0

            # geodesic distances in metres, NaN on padding
            d = _geodesic_distances(cell_ids[rows], disk, level, ellipsoid=ellipsoid)

            # Gaussian log-weights, -inf outside the radius and on padding
            inside = valid_hp & np.isfinite(d) & (d <= radius)
            w = np.where(inside, -(np.nan_to_num(d) ** 2) / (2.0 * sigma**2), -np.inf)
            del d

            # normalisation over the whole disk of each source (outside cells included)
            logZ[rows] = logsumexp(w, axis=1)

            # padding replaced by 0 so that searchsorted never sees -1
            ids = np.where(valid_hp, disk, 0).astype(np.uint64)
            del disk, valid_hp

            # keep only neighbours that belong to the domain, and map them to local
            # indices; a boolean mask keeps the order of the disk within each row
            pos = np.searchsorted(sorted_ids, ids.ravel()).reshape(ids.shape)
            np.clip(pos, 0, n - 1, out=pos)
            in_dom = (sorted_ids[pos] == ids) & inside
            del ids, inside

            counts[rows] = in_dom.sum(axis=1)
            column_parts.append(order[pos[in_dom]].astype(np.int32))
            # float64 until the normalisation of the sources, known after the last
            # block, is subtracted
            weight_parts.append(w[in_dom])
            del pos, in_dom, w

        row_offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=row_offsets[1:])
        total = int(row_offsets[-1])
        logger.debug(
            "sigma=%.4g km | rings=%s | candidates=%s | pairs=%s | table ~%.0f MB",
            sigma_km,
            rings,
            candidates,
            total,
            total * (4 + 4) / 1e6,
        )

        columns = np.empty(total, dtype=np.int32)
        log_weights = np.empty(total, dtype=np.float32)
        at = 0
        for k in range(len(column_parts)):
            # each part is released as soon as it is copied
            cols, w = column_parts[k], weight_parts[k]
            column_parts[k] = weight_parts[k] = None
            columns[at : at + cols.size] = cols
            log_weights[at : at + cols.size] = w - logZ[cols]
            at += cols.size
        tables.append((row_offsets, columns, log_weights))

    return tuple(tables)


def build_transitions(cell_ids, level, sigmas, truncate=4.0, ellipsoid="WGS84"):
    """
    Neighbours and log-transition weights for each sigma (km per time step).

    The tables of :py:func:`build_transitions_csr` (see there for the distances, the
    candidate cells and the normalisation), padded to rectangular arrays.
    :py:func:`viterbi_healpix` uses the CSR tables, which need less memory.

    Returns
    -------
    neighbors : tuple of numpy.ndarray of int, each shape (n, K_sigma)
        Local indices (0..n-1) of the predecessors j of each cell i.
        Padding entries point to i itself.
    logT : tuple of numpy.ndarray of float, each shape (n, K_sigma)
        log P(i | j) for j = neighbors[s, i, k].
        Padding entries are -inf.
    """
    all_nbr, all_logT = [], []
    for row_offsets, columns, log_weights in build_transitions_csr(
        cell_ids, level, sigmas, truncate=truncate, ellipsoid=ellipsoid
    ):
        n = row_offsets.size - 1
        counts = np.diff(row_offsets)
        # the maximum number of valid neighbours
        K = max(int(counts.max()) if n else 0, 1)
        filled = np.arange(K)[None, :] < counts[:, None]
        nbr = np.repeat(np.arange(n, dtype=np.int32)[:, None], K, axis=1)
        logT = np.full((n, K), -np.inf, dtype=np.float32)
        nbr[filled] = columns
        logT[filled] = log_weights
        all_nbr.append(nbr)
        all_logT.append(logT)

    # Each sigma has a different support radius and hence a different row width.
    # Keep its sparse table intact: stacking requires equal widths and padding
    # everything to the widest table wastes memory without changing the model.
    return tuple(all_nbr), tuple(all_logT)


def _transition_sigma_indices(predictor_index, n_sigmas):
    """Index of the sigma of each transition ``t - 1 -> t``, after validation.

    Every index is validated, including the last one that no transition uses.
    As in the HMM filter, the transition from step ``t - 1`` to step ``t`` uses
    the index of step ``t - 1``.

    Parameters
    ----------
    predictor_index : numpy.ndarray of int, shape (T,)
        The index into the list of sigmas, one per time step.
    n_sigmas : int
        Length of the list of sigmas.

    Returns
    -------
    numpy.ndarray of int, shape (T - 1,)
        ``predictor_index[:-1]``.
    """
    if np.any((predictor_index < 0) | (predictor_index >= n_sigmas)):
        raise ValueError("predictor_index is out of range of the sigma list")
    return predictor_index[:-1]


def _grid_ellipsoid(emission):
    """Ellipsoid of the HEALPix grid of ``emission`` (the default if not recorded)."""
    try:
        ellipsoid = getattr(emission.dggs.grid_info, "ellipsoid", None)
    except ValueError:
        # no DGGS index on the dataset
        ellipsoid = None
    if ellipsoid is None:
        ellipsoid = emission["cell_ids"].attrs.get("ellipsoid")
    return resolve_ellipsoid(ellipsoid, stacklevel=3)


def _log_probability(values, what, out=None, rtol=1e-12):
    """Log of probabilities: NaN is zero, round-off negatives are zero, no warning.

    NaN counts as zero (land cells are NaN in the emissions). A value in
    ``[-tol, 0)``, with ``tol = rtol * max(|values|)`` of the array, is round-off
    (of a convolution, say) and counts as zero. Its log is ``-inf``, without
    warning.

    Parameters
    ----------
    values : array-like
        The probabilities.
    what : str
        Name of the array, for the error message.
    out : numpy.ndarray of float64, optional
        Array of the shape of ``values`` that receives the result (it may be a view).
        Without it, a new array.
    rtol : float, default 1e-12
        Relative tolerance of the round-off.

    Raises
    ------
    ValueError
        If a value is infinite or below ``-tol``.
    """
    v = np.array(values, dtype=np.float64) if out is None else out
    if out is not None:
        np.copyto(v, values)
    if v.size == 0:
        return v
    np.nan_to_num(v, copy=False, nan=0.0, posinf=np.inf, neginf=-np.inf)
    high, low = v.max(), v.min()
    if np.isinf(high) or np.isinf(low):
        raise ValueError(f"{what} has infinite values")
    if low < -rtol * max(high, -low):
        raise ValueError(
            f"{what} has negative values (minimum {low:g}): probabilities are >= 0"
        )
    np.maximum(v, 0.0, out=v)
    with np.errstate(divide="ignore"):
        np.log(v, out=v)
    return v


def viterbi_healpix(emission, sigmas, truncate=4.0, ellipsoid=None, level=None):
    """
    Viterbi decoding on a HEALPix grid, with a sigma that may change per time step.

    Parameters
    ----------
    emission : xarray.Dataset
        Dimensions (time, cells) for 'pdf'; 'initial' on cells;
        'mask' on cells (True = ocean); 'predictor_index' on time
        (index into `sigmas`; as in the HMM filter, the transition from
        step ``t`` to step ``t + 1`` uses the index of step ``t``, so the
        index of the last step is not used); and 'cell_ids'.
    sigmas : sequence of float or pint.Quantity
        Standard deviations in km per time step (a bare number below 0.1 km is
        refused).
    truncate : float, default 4.0
        Truncation radius in units of sigma.
    ellipsoid : ellipsoid-like, optional
        Reference ellipsoid of the HEALPix grid. By default, the ellipsoid
        recorded with the grid of ``emission`` (``"WGS84"`` if there is none):
        the cell ids only give the right positions on the ellipsoid they were
        computed for.

    Returns
    -------
    xarray.Dataset
        Most probable track, with 'cell_ids', 'longitude' and 'latitude' on time.

    Raises
    ------
    ValueError
        If ``initial`` or ``pdf[1:]`` has an infinite value or a negative one beyond
        round-off (see Notes), or if every path has zero probability.

    Notes
    -----
    Same convention as the forward filter (:py:func:`pangeo_fish.hmm.filter.forward`)
    and as :py:func:`viterbi_mixed_healpix`: step 0 is ``initial`` as given. It is
    neither multiplied by ``pdf[0]`` (which is not used) nor masked by ``mask``;
    ``mask`` applies from step 1 on (the filter masks what it predicts). NaN in
    ``mask`` counts as not water.

    NaN in ``initial`` and ``pdf`` counts as zero. A value in ``[-tol, 0)`` with
    ``tol = 1e-12 * max(|values|)`` of the array (convolution round-off) counts as
    zero, so its log is ``-inf`` without warning; a value below ``-tol`` raises
    ``ValueError`` naming the array.
    """
    if ellipsoid is None:
        ellipsoid = _grid_ellipsoid(emission)
    if level is None:
        level = emission.dggs.grid_info.level

    sigmas = np.asarray(lengths_to_km(_as_sequence(sigmas)), dtype=float)
    cell_ids = np.asarray(emission["cell_ids"].values, dtype=np.uint64)

    pdf = emission["pdf"].transpose("time", "cells").values
    initial = emission["initial"].transpose("cells").values
    # as in the filter: NaN is not water
    ocean = np.nan_to_num(emission["mask"].transpose("cells").values, nan=0) > 0
    predictor_index = np.asarray(emission["predictor_index"].values, dtype=int)

    T, n = pdf.shape
    sig_idx = _transition_sigma_indices(predictor_index, len(sigmas))

    # emissions in log space; the first step uses the initial distribution
    # (pdf[0] is not used, so it is not checked)
    logE = np.empty(pdf.shape, dtype=np.float64)
    _log_probability(pdf[1:], "pdf", out=logE[1:])
    _log_probability(initial, "initial", out=logE[0])
    # sigmas arrondis pour éviter les doublons dus au flottant
    sigmas_r = np.array([float(f"{s:.10g}") for s in sigmas])

    # Only build tables for sigmas used by outgoing transitions.
    unique_vals, sig_idx_u = np.unique(sigmas_r[sig_idx], return_inverse=True)
    tables = build_transitions_csr(
        cell_ids,
        level,
        [KmLength(v) for v in unique_vals],  # checked above
        truncate=truncate,
        ellipsoid=ellipsoid,
    )
    # step 0 is the initial distribution as given, not masked (as in the filter)
    M = logE[0].copy()
    best = np.empty(n, dtype=np.float64)
    back = np.zeros((T, n), dtype=np.int32)

    for t in range(1, T):
        # same convention as hmm.filter: the transition t - 1 -> t uses the
        # index of the step it starts from
        row_offsets, columns, log_weights = tables[sig_idx_u[t - 1]]
        # row by row: no work array of the size of the table
        _viterbi_csr_step(
            M, row_offsets, columns, log_weights, logE[t], ocean, best, back[t]
        )
        M, best = best, M

    if not np.isfinite(M).any():
        raise ValueError("no feasible path: all final scores are zero")

    # backtracking
    path = np.empty(T, dtype=np.int64)
    path[-1] = np.argmax(M)
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]

    cell_path = cell_ids[path]
    lon, lat = hgn.healpix_to_lonlat(cell_path, level, ellipsoid=ellipsoid)

    return xr.Dataset(
        {
            "cell_ids": ("time", cell_path),
            "longitude": ("time", np.asarray(lon)),
            "latitude": ("time", np.asarray(lat)),
        },
        coords={"time": emission["time"].values},
    )


@numba.njit
def _viterbi_csr_step(
    previous, row_offsets, columns, log_weights, log_emission, ocean, best, sources
):
    """One max-product step over a CSR operator (rows are targets, columns sources).

    Writes into ``best`` the best score of each target leaf (-inf on a leaf that is
    not ocean) and into ``sources`` the leaf it comes from. A target without a
    finite score keeps source 0 and score -inf, which the backtracking never reads.
    """
    for target in range(previous.size):
        top = -np.inf
        origin = 0
        for k in range(row_offsets[target], row_offsets[target + 1]):
            source = columns[k]
            score = previous[source] + log_weights[k]
            if score > top:
                top = score
                origin = source
        sources[target] = origin
        if ocean[target]:
            best[target] = top + log_emission[target]
        else:
            best[target] = -np.inf


@numba.njit
def _csr_log_diagonal(row_offsets, columns, log_weights, out):
    """Write into ``out`` the log weight of the pair ``(j, j)`` of each leaf ``j``
    (-inf where the operator has no such pair)."""
    out[:] = -np.inf
    for target in range(out.size):
        for k in range(row_offsets[target], row_offsets[target + 1]):
            if columns[k] == target:
                out[target] = log_weights[k]
                break


def _log_water_area(leaf_set, blocked):
    """Log of the water area of each leaf (km2): leaf area times ``wet_fraction``.

    The same weight as the one the movement kernel gives a target leaf
    (``healpix_analyse``, ``area_weights`` with ``wet_fraction``). Blocked leaves
    are never visited and get 0 (their water fraction may be zero).
    """
    from pangeo_fish.mixed import water_area_km2

    area = water_area_km2(leaf_set)
    free = ~blocked
    if not (np.isfinite(area[free]).all() and (area[free] > 0).all()):
        raise ValueError(
            "every leaf that is not blocked needs a positive water area (leaf area"
            " times wet_fraction) to decode on densities"
        )
    return np.where(free, np.log(np.where(free, area, 1.0)), 0.0)


def viterbi_mixed_healpix(emission, kernels, sigmas):
    """
    Viterbi decoding on a mixed-level grid, with a sigma that may change per step.

    The transitions are the rows of ``kernels.csr_arrays(sigma)``: the weight of
    moving from leaf ``j`` to leaf ``i`` is ``A[i, j]``, as in the forward pass of
    the HMM. A zero weight is not a transition. Nothing is built here: no neighbour
    search, no second operator.

    The path is decoded on **densities** and with the **shape of the kernel**, not
    on the masses of the operator. The kernel is
    ``A[i, j] = w[i] * g(d[i, j]) / Z[j]``: ``w`` the water area of a leaf (leaf
    area times ``wet_fraction``), ``g`` the Gaussian of the distance through water
    and ``Z[j]`` the sum that keeps the mass of ``j`` on the water (land reflects).
    The score of a move from ``j`` to ``i`` is

        ``S[i, j] = (A[i, j] / w[i]) / (A[j, j] / w[j]) = g(d[i, j]) / g(d[j, j])``

    so staying scores 1 in every leaf, a longer move keeps its distance penalty
    and a move the operator forbids stays forbidden. The score of a path is
    ``initial[i0] / w[i0] * prod S[i_t, i_t-1] * pdf[t, i_t]``. ``pdf`` is a
    likelihood (no area) and is used as it is.

    Why not the masses, or ``A / w``: with masses, a coarse leaf collects the mass
    of its whole area at every step (a level-11 leaf beats a level-15 one by up to
    a factor 256 per step) and the track runs where the posterior is negligible.
    With ``A[i, j] / w[i]`` alone, ``1 / Z[j]`` remains: a confined leaf (a dead
    end, a leaf cut off by land, a leaf with little water) keeps almost all its
    mass and its self-transition density ``1 / Z`` is large, so the track parks
    there at every step against the evidence. Cancelling ``Z`` gives the
    objective of the uniform decoder, whose ``full_disc`` kernel has the same
    ``Z`` everywhere. The filter and the smoother keep the mass-conserving
    operator; only the decoding objective differs.

    Parameters
    ----------
    emission : xarray.Dataset
        Dimensions (time, cells) for ``pdf``; ``initial`` on cells; a ``zuniq``
        coordinate on cells, on the leaves of ``kernels.leaf_set`` in the same order
        (a different order raises before any computation); optional ``mask`` on
        cells (True = ocean; applies from step 1 on; leaves that the leaf set
        blocks are never visited);
        optional ``predictor_index`` on time (index into ``sigmas``; the transition
        from step ``t - 1`` to step ``t`` uses the index of step ``t - 1``, so the
        index of the last step is not used). Without ``predictor_index`` there must
        be one sigma. For multiple time steps, include any recapture likelihood
        in the last slice of the combined ``pdf``. The decoder reads it from
        ``pdf``. A one-step decode uses only the release density.
    kernels : pangeo_fish.hmm.mixed.MixedWaterKernels
        The movement kernels, the same object as the one of the predictor.
    sigmas : sequence of float or pint.Quantity
        Standard deviations in km per time step (a bare number below 0.1 km is
        refused).

    Returns
    -------
    xarray.Dataset
        Most probable track, with ``zuniq``, ``longitude`` and ``latitude`` on time.
        The centres come from the leaf set (healpix-geo, on its ellipsoid).

    Raises
    ------
    ValueError
        If the leaves of ``emission`` are not those of ``kernels``, if
        ``predictor_index`` is out of range, or if every path has zero probability.

    Notes
    -----
    The scores are float64. The log weights of every sigma in use are kept for the
    whole pass: one set of CSR arrays (8 bytes per non-zero weight for the logs, plus
    the column indices) per distinct sigma, beyond the bound of the kernel cache.
    The sigmas are used exactly as given, so the operators are the ones the
    predictor built and no new build happens. The back-pointers take the smallest
    unsigned integer type that holds a leaf position (``numpy.min_scalar_type``:
    2 bytes for fewer than 65536 leaves), for ``(T - 1) * n_leaves`` entries.
    NaN counts as zero and round-off negatives count as zero, with the same rule as
    :py:func:`viterbi_healpix` (``tol = 1e-12 * max(|values|)``, here of ``initial``
    and of each step of ``pdf``); a value below ``-tol`` raises ``ValueError``. NaN
    in ``mask`` counts as not water. The first step is not masked by ``mask``, as
    in the forward filter, only the blocked leaves are excluded from it.
    """
    from pangeo_fish.mixed import check_same_leaves

    leaf_set = kernels.leaf_set
    # before any computation: with numpy arrays inside, nothing else would check it
    check_same_leaves(leaf_set, emission, names=("the kernel leaf set", "emission"))

    sigmas = np.asarray(lengths_to_km(_as_sequence(sigmas)), dtype=float)
    pdf = emission["pdf"].transpose("time", "cells").values
    initial = emission["initial"].transpose("cells").values
    T, n = pdf.shape

    blocked = np.asarray(leaf_set.blocked, dtype=bool)
    ocean = ~blocked
    if "mask" in emission:
        mask_values = emission["mask"].transpose("cells").values
        ocean = ocean & (np.nan_to_num(mask_values, nan=0) > 0)

    if "predictor_index" in emission:
        predictor_index = np.asarray(emission["predictor_index"].values, dtype=int)
    elif len(sigmas) == 1:
        predictor_index = np.zeros(T, dtype=int)
    else:
        raise ValueError("predictor_index is needed when there are several sigmas")
    sig_idx = _transition_sigma_indices(predictor_index, len(sigmas))

    # the exact sigmas: the kernel cache keys on them, so a rounded value would build
    # a second operator and decode with a model that is not the one of the filter.
    # Only the sigmas of a transition are built.
    unique_vals, sig_idx_u = np.unique(sigmas[sig_idx], return_inverse=True)
    # decode on densities with the shape of the kernel:
    # log S[i, j] = log A[i, j] - log w[i] + (log w[j] - log A[j, j]).
    # The source term is added to the scores before a step and the target term to
    # the emission, so the weights are used as they are (no weight-sized array).
    log_area = _log_water_area(leaf_set, blocked)
    transitions = []
    for sigma in unique_vals:
        operator = kernels.csr_arrays(float(sigma))
        if operator.n_columns != n or len(operator.row_offsets) != n + 1:
            raise ValueError("the operator does not have one row and column per leaf")
        row_offsets = np.asarray(operator.row_offsets)
        columns = np.asarray(operator.column_indices)
        with np.errstate(divide="ignore"):
            log_weights = np.log(np.asarray(operator.weights, dtype=np.float64))
        log_diagonal = np.empty(n, dtype=np.float64)
        _csr_log_diagonal(row_offsets, columns, log_weights, log_diagonal)
        if not np.isfinite(log_diagonal[~blocked]).all():
            raise ValueError(
                f"the operator of sigma={float(sigma):g} km has no positive weight"
                " from a water leaf to itself: the decoder needs it to cancel the"
                " normalisation of the kernel"
            )
        source_shift = np.where(blocked, 0.0, log_area - log_diagonal)
        transitions.append((row_offsets, columns, log_weights, source_shift))

    def log_of(values, what):
        return _log_probability(values, what)

    # the first step uses the initial distribution; as in the forward filter it is
    # not masked by ``mask`` (the filter masks what it predicts), only blocked
    # leaves are out
    score = np.where(~blocked, log_of(initial, "initial") - log_area, -np.inf)
    # back[t - 1] holds the sources of step t; step 0 has none
    back = np.zeros((max(T - 1, 0), n), dtype=np.min_scalar_type(max(n - 1, 0)))
    best = np.empty(n, dtype=np.float64)
    for t in range(1, T):
        # the transition t - 1 -> t uses the index of the step it starts from
        row_offsets, columns, log_weights, source_shift = transitions[sig_idx_u[t - 1]]
        _viterbi_csr_step(
            score + source_shift,
            row_offsets,
            columns,
            log_weights,
            log_of(pdf[t], "pdf") - log_area,
            ocean,
            best,
            back[t - 1],
        )
        score, best = best, score

    score = np.where(np.isnan(score), -np.inf, score)
    if not np.isfinite(score).any():
        raise ValueError("no feasible path: all final scores are zero")

    path = np.empty(T, dtype=np.int64)
    path[-1] = np.argmax(score)
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t - 1, path[t]]

    return xr.Dataset(
        {
            "zuniq": ("time", leaf_set.zuniq[path], emission["zuniq"].attrs),
            "longitude": ("time", leaf_set.lon[path]),
            "latitude": ("time", leaf_set.lat[path]),
        },
        coords={"time": emission["time"].values},
    )


def _leaf_masses(states, leaf_set):
    """``states`` of a mixed-level grid as a ``(time, leaves)`` array, NaN as zero."""
    from pangeo_fish.mixed import check_same_leaves

    check_same_leaves(leaf_set, states, names=("the leaf set", "states"))
    masses = states["states"].transpose("time", "cells").fillna(0).values
    return np.asarray(masses, dtype=np.float64)


def _leaf_track(states, leaf_set, position):
    """A track from one leaf position per time step (``zuniq``, centres of the leaf set)."""
    return xr.Dataset(
        {
            "zuniq": ("time", leaf_set.zuniq[position], states["zuniq"].attrs),
            "longitude": ("time", leaf_set.lon[position]),
            "latitude": ("time", leaf_set.lat[position]),
        },
        coords={"time": states["time"].values},
    )


def mixed_states_density(states, leaf_set):
    """``states`` divided by the water area of each leaf, as ``(time, leaves)``.

    The water area is the leaf area times ``wet_fraction``
    (:py:func:`pangeo_fish.mixed.water_area_km2`), the area that the movement
    kernel gives a target leaf, in km2. It differs from the ``states_density``
    variable that ``compute_states`` writes (divided by the whole leaf area)
    where a leaf is partly land.

    Parameters
    ----------
    states : xarray.Dataset
        ``states`` on (time, cells), with a ``zuniq`` coordinate on the leaves of
        ``leaf_set`` in the same order (a different order raises). NaN counts as zero.
    leaf_set : pangeo_fish.mixed.LeafSet

    Returns
    -------
    xarray.DataArray
        Dimensions (time, cells), with ``zuniq`` and ``time``, units km-2.
    """
    from pangeo_fish.mixed import water_area_km2

    masses = _leaf_masses(states, leaf_set)
    area = water_area_km2(leaf_set)
    return xr.DataArray(
        masses / area,
        dims=("time", "cells"),
        coords={
            "time": states["time"].values,
            "zuniq": ("cells", states["zuniq"].values, states["zuniq"].attrs),
        },
        attrs={"units": "km-2", "long_name": "probability per km2 of water"},
    )


def mean_track_mixed(states, leaf_set):
    """Mean track on a mixed-level grid: the ``states``-weighted mean of the leaf centres.

    The same definition as :py:func:`mean_track` on a uniform grid (a weighted mean of
    longitude and latitude of the centres, which come from ``healpix-geo`` on the
    ellipsoid of the leaf set), with the weights the probability mass of each leaf.
    The longitudes are taken relative to the most probable leaf of the step, so that a
    cloud across the 0 or 180 degree meridian is not averaged across the globe.

    Parameters
    ----------
    states : xarray.Dataset
        As in :py:func:`mixed_states_density`.
    leaf_set : pangeo_fish.mixed.LeafSet

    Returns
    -------
    xarray.Dataset
        ``longitude`` and ``latitude`` on ``time``.

    Raises
    ------
    ValueError
        If the states of a step have no mass on a water (unblocked) leaf.
    """
    # blocked leaves (land) carry no position: their mass is not part of the mean
    masses = np.where(
        np.asarray(leaf_set.blocked, dtype=bool)[None, :],
        0.0,
        _leaf_masses(states, leaf_set),
    )
    total = masses.sum(axis=1)
    if not (total > 0).all():
        step = int(np.flatnonzero(~(total > 0))[0])
        raise ValueError(
            f"the states of step {step} have no mass on a water leaf: no mean position"
        )
    # an offset of at most 180 degrees to the most probable leaf, then back
    anchor = leaf_set.lon[masses.argmax(axis=1)]
    offset = (leaf_set.lon[None, :] - anchor[:, None] + 180.0) % 360.0 - 180.0
    lon = anchor + (masses * offset).sum(axis=1) / total
    lat = (masses * leaf_set.lat[None, :]).sum(axis=1) / total
    return xr.Dataset(
        {"longitude": ("time", lon), "latitude": ("time", lat)},
        coords={"time": states["time"].values},
    )


def modal_track_mixed(states, leaf_set):
    """Modal track on a mixed-level grid: per step the leaf of the largest density.

    The density is ``states`` over the water area of the leaf
    (:py:func:`mixed_states_density`): masses of leaves of different sizes are not
    comparable, a coarse leaf holds more mass than a fine one at the same density.
    Only unblocked leaves with positive finite density are eligible.
    Ties go to the first eligible leaf.

    Parameters
    ----------
    states : xarray.Dataset
        As in :py:func:`mixed_states_density`.
    leaf_set : pangeo_fish.mixed.LeafSet

    Returns
    -------
    xarray.Dataset
        ``zuniq``, ``longitude`` and ``latitude`` on ``time``.

    Raises
    ------
    ValueError
        If any time step has no unblocked leaf with positive finite density.
    """
    density = mixed_states_density(states, leaf_set).values
    eligible = (~leaf_set.blocked) & (density > 0) & np.isfinite(density)
    missing = np.flatnonzero(~eligible.any(axis=1))
    if missing.size:
        raise ValueError(f"step {missing[0]} has no positive finite water density")
    density[~eligible] = -np.inf
    return _leaf_track(states, leaf_set, density.argmax(axis=1))


def viterbi_posterior_mixed(states_density, kernels, sigmas, predictor_index=None):
    """Posterior Viterbi on a mixed-level grid: the best line through the posterior.

    Maximises ``sum_t log states_density(t, i_t)`` over the paths whose every move
    ``i_{t-1} -> i_t`` is inside the support of the movement operator of the step:
    the non-zero entries of ``kernels.csr_arrays(sigma)``. The weights of the
    operator are not used (log weight 0 on the support, -inf elsewhere): the
    posterior already holds the forward and the backward information, so this is
    one connected line through the posterior cloud. The emission-based decoder
    (:py:func:`viterbi_mixed_healpix`) uses the movement weights to score its path.

    The step machinery is the one of :py:func:`viterbi_mixed_healpix`.

    Parameters
    ----------
    states_density : xarray.DataArray
        Probability per area, dimensions (time, cells), with a ``zuniq`` coordinate on
        the leaves of ``kernels.leaf_set`` in the same order (a different order raises
        before any computation). Zero is allowed (log 0 is -inf), NaN counts as zero,
        round-off negatives count as zero as in :py:func:`viterbi_mixed_healpix`.
        See :py:func:`mixed_states_density`. Blocked leaves are never visited.
    kernels : pangeo_fish.hmm.mixed.MixedWaterKernels
    sigmas : sequence of float or pint.Quantity
        Standard deviations in km per time step.
    predictor_index : array-like of int, optional
        One index into ``sigmas`` per time step; the move from step ``t - 1`` to
        step ``t`` uses the index of step ``t - 1``. Needed when there are several
        sigmas.

    Returns
    -------
    xarray.Dataset
        ``zuniq``, ``longitude`` and ``latitude`` on ``time``.

    Raises
    ------
    ValueError
        If the leaves differ from the kernels, the time window is empty,
        ``predictor_index`` is missing or out of range, or no feasible path exists.
    """
    from pangeo_fish.mixed import check_same_leaves

    leaf_set = kernels.leaf_set
    check_same_leaves(
        leaf_set, states_density, names=("the kernel leaf set", "states_density")
    )
    if not states_density.sizes["time"]:
        raise ValueError("states_density must contain at least one time step")
    sigmas = np.asarray(lengths_to_km(_as_sequence(sigmas)), dtype=float)
    density = states_density.transpose("time", "cells").values
    T, n = density.shape

    if predictor_index is not None:
        predictor_index = np.asarray(predictor_index, dtype=int)
        if predictor_index.shape != (T,):
            raise ValueError("predictor_index needs one entry per time step")
    elif len(sigmas) == 1:
        predictor_index = np.zeros(T, dtype=int)
    else:
        raise ValueError("predictor_index is needed when there are several sigmas")
    sig_idx = _transition_sigma_indices(predictor_index, len(sigmas))

    unique_vals, sig_idx_u = np.unique(sigmas[sig_idx], return_inverse=True)
    transitions = []
    for sigma in unique_vals:
        operator = kernels.csr_arrays(float(sigma))
        if operator.n_columns != n or len(operator.row_offsets) != n + 1:
            raise ValueError("the operator does not have one row and column per leaf")
        # the support only: 0 where the operator has a weight, -inf elsewhere
        support = np.where(np.asarray(operator.weights) > 0, 0.0, -np.inf)
        transitions.append((operator.row_offsets, operator.column_indices, support))

    blocked = np.asarray(leaf_set.blocked, dtype=bool)
    ocean = ~blocked
    score = np.where(ocean, _log_probability(density[0], "states_density"), -np.inf)
    back = np.zeros((max(T - 1, 0), n), dtype=np.min_scalar_type(max(n - 1, 0)))
    best = np.empty(n, dtype=np.float64)
    for t in range(1, T):
        _viterbi_csr_step(
            score,
            *transitions[sig_idx_u[t - 1]],
            _log_probability(density[t], "states_density"),
            ocean,
            best,
            back[t - 1],
        )
        score, best = best, score

    if not np.isfinite(score).any():
        raise ValueError(
            "no feasible path: no sequence of leaves with non-zero density has every"
            " move inside the support of the movement operator"
        )
    path = np.empty(T, dtype=np.int64)
    path[-1] = np.argmax(score)
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t - 1, path[t]]
    return _leaf_track(states_density, leaf_set, path)
