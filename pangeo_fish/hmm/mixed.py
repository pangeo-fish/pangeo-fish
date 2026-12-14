"""Movement kernels on a mixed-level grid, one per sigma, kept in a bounded cache.

The geometry (neighbours, distances through water, lattice correction, weights and
transpose) is computed by ``healpix_analyse``; this module only decides when to
call it and what to keep. Lengths go to the library in metres.

Two ways to build the operator of a sigma, chosen by ``max_step_km``:

* ``max_step_km`` given: the distances through water are computed once, up to that
  radius (``multiorder_obstacle_distances``), and the operator of each sigma is made
  from them (``multiorder_filter_operator_from_distances``) with
  ``truncate = max_step_km / sigma``. The weights are the ones of a direct build.
* ``max_step_km`` not given: the kernel radius follows sigma (``truncate`` times
  sigma), so there is no radius that serves every sigma, and one direct build
  (``multiorder_filter_operator``) is made per sigma. A joint search over sigma
  therefore costs one full build per new sigma.
"""

from __future__ import annotations

import threading
import warnings
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from pangeo_fish.lengths import length_to_km
from pangeo_fish.mixed import ELLIPSOIDS, LeafSet

__all__ = ["MixedWaterKernels"]

CSR_BACKENDS = ("torch", "scipy", "gather")
LAND_HANDLING = ("lattice", "none")
SHORTEST_PATH = ("scipy", "builtin")


@dataclass
class _Entry:
    # the forward tuple is kept for the "gather" backend only: with a CSR backend it
    # is dropped once the matrix is built and read back from the matrix on demand
    operator: object = None
    transpose: object = None
    csr: object = None
    csr_transpose: object = None


def _readonly(operator):
    """The fields of a ``FilterOperator`` as read-only views (no copy)."""
    import healpix_analyse

    views = []
    for array in operator[:3]:
        view = np.asarray(array).view()
        view.flags.writeable = False
        views.append(view)
    return healpix_analyse.FilterOperator(*views, int(operator[3]))


def _forward(entry):
    """The forward operator of an entry, read-only, from the tuple or the matrix."""
    if entry.operator is not None:
        return _readonly(entry.operator)
    return entry.csr.to_filter_operator()  # read-only views of the matrix arrays


def _positive(value, name):
    value = float(value)
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return value


DEFAULT_CSR_BACKEND = "scipy"


def _library_error(error):
    return ValueError(f"the leaf set cannot be used for the movement kernel: {error}")


class MixedWaterKernels:
    """Movement operators on the leaves of a mixed-level grid, built once per sigma.

    The operator ``A`` maps a state over the leaves one time step forward:
    ``A[i, j]`` is the weight of moving from leaf ``j`` to leaf ``i``, and the
    weights that leave one leaf sum to one (``normalization="source"``, the only
    one offered). The backward pass of the smoother needs ``A.T``, made with
    ``healpix_analyse.transpose_filter_operator``.

    Parameters
    ----------
    leaf_set : pangeo_fish.mixed.LeafSet
        From :py:func:`pangeo_fish.mixed.read_leaf_set`. Its ``blocked``,
        ``wet_fraction`` and ``contacts`` are passed as ``open_fraction`` and ``passages``.
    land_handling : {"lattice", "none"}, default: "lattice"
        ``"lattice"``: ``correction="lattice"`` with the blocked leaves as land
        (dry leaves are in the set). ``"none"``: no lattice correction; the leaves
        that the mask marks dry are still blocked, and a place without a leaf is
        land.
    shortest_path : {"scipy", "builtin"}, default: "scipy"
        The shortest path search of the library.
    max_step_km : float or pint.Quantity, optional
        Hard cap on the kernel radius per time step. When given, the distances are
        computed once (now) and every sigma reuses them. ``truncate`` is ignored and
        each sigma uses ``truncate = max_step_km / sigma``. A sigma above
        ``max_step_km`` raises a ``ValueError``: the width may not exceed the cap.
        Between the two, when ``4 * sigma`` (the usual cut) exceeds ``max_step_km``,
        the kernel is the Gaussian cut at ``max_step_km``. A cap, or a sigma, below
        the distance to the nearest leaf gives (nearly) the identity operator; the
        weights are ``exp(-0.5 (d / sigma)^2)``, so a small sigma leaves a leaf stuck
        whatever the cap (see :py:func:`pangeo_fish.mixed.stuck_leaves`).
    truncate : float, default: 4.0
        Kernel radius in units of sigma, used when ``max_step_km`` is not given.
    ellipsoid : {"WGS84", "sphere"}, optional
        Must equal ``leaf_set.ellipsoid``. ``"sphere"`` is for regression tests
        and warns once, when the object is made.
    maxsize : int, default: 3
        Number of sigmas whose operators are kept (least recently used leaves
        first). Set it to at least the number of distinct sigmas of a run:
        with fewer, a pass over the time steps rebuilds operators (a full
        shortest path search each when ``max_step_km`` is not given).

    csr_backend : {None, "torch", "scipy", "gather"}, default: None
        How the predictor applies the operators. ``"torch"`` and ``"scipy"``:
        ``healpix_analyse.filter_operator_csr``, a CSR matrix built once per
        operator (and once per transpose) and kept in the cache (the operator tuple
        is dropped once the matrix is built), applied
        by a sparse matrix-vector product (``"torch"`` is threaded). ``"gather"``:
        the previous path, ``apply_filter_operator`` at every step, kept for
        comparison. ``None``: ``"scipy"`` (one thread, safe everywhere). ``"torch"``
        is faster but only when chosen: with a numpy from conda-forge imported
        before a pip torch (two OpenMP runtimes) it can crash with several
        threads, see ``docs/choosing-conv-method.md``. The results are the same
        to rounding. Float32 inputs are computed in float64 and cast back, so
        the CSR keeps one copy of its weights.

    Notes
    -----
    What is kept: for each of the last ``maxsize`` sigmas, with a CSR backend the
    CSR matrix of the forward operator (the operator tuple is dropped once the
    matrix is built; :py:meth:`operator` and :py:meth:`csr_arrays` return views of
    its arrays), the CSR matrix of the backward direction once the backward pass
    asked for it (built without a transpose tuple), and the transpose tuple only
    if :py:meth:`transpose` was called. With ``"gather"``, the operator tuple and
    its transpose tuple. With ``max_step_km`` the distances (one pair per leaf pair within
    the radius) are kept as long as the object lives; they are not counted in
    ``maxsize``. Nothing else is cached. The cache is guarded by a lock.
    """

    def __init__(
        self,
        leaf_set: LeafSet,
        *,
        land_handling: str = "lattice",
        shortest_path: str = "scipy",
        max_step_km=None,
        truncate: float = 4.0,
        ellipsoid: str | None = None,
        maxsize: int = 3,
        csr_backend: str | None = None,
    ):
        if csr_backend is not None and csr_backend not in CSR_BACKENDS:
            raise ValueError(
                f"csr_backend must be None or one of {CSR_BACKENDS}, got {csr_backend!r}"
            )
        if land_handling not in LAND_HANDLING:
            raise ValueError(
                f"land_handling must be one of {LAND_HANDLING}, got {land_handling!r}"
            )
        if shortest_path not in SHORTEST_PATH:
            raise ValueError(
                f"shortest_path must be one of {SHORTEST_PATH}, got {shortest_path!r}"
            )
        if int(maxsize) != maxsize or maxsize < 1:
            raise ValueError(f"maxsize must be a positive integer, got {maxsize!r}")
        if leaf_set.blocked.all():
            raise ValueError(
                "every leaf is blocked: the operator would be empty and every state"
                " zero. Check the mask of the leaf set."
            )
        if leaf_set.ellipsoid not in ELLIPSOIDS:
            raise ValueError(
                f"the ellipsoid must be one of {ELLIPSOIDS}, got {leaf_set.ellipsoid!r}"
            )
        if ellipsoid is not None:
            from pangeo_fish.dggs import canonical_ellipsoid

            if canonical_ellipsoid(ellipsoid) != leaf_set.ellipsoid:
                raise ValueError(
                    f"ellipsoid={ellipsoid!r} differs from the ellipsoid of the leaf"
                    f" set ({leaf_set.ellipsoid!r}): the leaf centres and the kernel"
                    " must use the same one"
                )
        if leaf_set.ellipsoid == "sphere":
            warnings.warn(
                'ellipsoid="sphere" is for regression tests: the kernel is'
                " measured on a sphere, not on WGS84",
                UserWarning,
                stacklevel=2,
            )

        self.leaf_set = leaf_set
        self.land_handling = land_handling
        self.shortest_path = shortest_path
        self.maxsize = int(maxsize)
        self.csr_backend = csr_backend or DEFAULT_CSR_BACKEND  # the resolved value
        self.truncate = _positive(truncate, "truncate")
        self.max_step_km = (
            None
            if max_step_km is None
            else float(length_to_km(max_step_km, "max_step_km", min_bare_km=0))
        )
        self._settings = {
            "correction": "lattice" if land_handling == "lattice" else "none",
            "blocked": leaf_set.blocked,
            "shortest_path": shortest_path,
            "open_fraction": leaf_set.wet_fraction,
            "passages": leaf_set.contacts,
            "ellipsoid": leaf_set.ellipsoid,
        }
        self._entries: OrderedDict[float, _Entry] = OrderedDict()
        self._lock = threading.Lock()
        self._distances = None
        if self.max_step_km is not None:
            import healpix_analyse

            try:
                self._distances = healpix_analyse.multiorder_obstacle_distances(
                    leaf_set.levels,
                    leaf_set.ids,
                    max_distance_m=self.max_step_km * 1000.0,
                    **self._settings,
                )
            except ValueError as error:
                raise _library_error(error) from error

    @property
    def settings(self) -> dict:
        """The plain settings, for the record of a run (no arrays, no operators)."""
        return {
            "land_handling": self.land_handling,
            "shortest_path": self.shortest_path,
            "max_step_km": self.max_step_km,
            "truncate": self.truncate,
            "kernel_cache_size": self.maxsize,
            "csr_backend": self.csr_backend,
            "ellipsoid": self.leaf_set.ellipsoid,
        }

    @property
    def cached_sigmas(self) -> list[float]:
        """The sigmas (km) whose operators are kept, least recently used first."""
        return [key / 1000.0 for key in self._entries]

    def _build(self, sigma_m: float):
        """Build the forward movement operator for one sigma."""
        import healpix_analyse

        if self._distances is None:
            try:
                return healpix_analyse.multiorder_filter_operator(
                    self.leaf_set.levels,
                    self.leaf_set.ids,
                    sigma_m=sigma_m,
                    truncate=self.truncate,
                    normalization="source",
                    **self._settings,
                )
            except ValueError as error:
                raise _library_error(error) from error
        radius = self._distances.max_distance_m
        truncate = radius / sigma_m
        while truncate * sigma_m > radius:  # the library refuses a rounding excess
            truncate = np.nextafter(truncate, 0.0)
        return healpix_analyse.multiorder_filter_operator_from_distances(
            self._distances,
            sigma_m=sigma_m,
            truncate=float(truncate),
            normalization="source",
        )

    def _new_entry(self, sigma_m: float) -> _Entry:
        operator = self._build(sigma_m)
        if self.csr_backend == "gather":
            return _Entry(operator)
        import healpix_analyse

        # the tuple (about 16 bytes per non-zero) is not kept next to the matrix
        return _Entry(
            csr=healpix_analyse.filter_operator_csr(operator, backend=self.csr_backend)
        )

    def _entry(self, sigma_km) -> _Entry:
        sigma_km = float(length_to_km(sigma_km, "sigma"))
        if self.max_step_km is not None and sigma_km > self.max_step_km:
            raise ValueError(
                f"sigma={sigma_km:g} km is wider than max_step_km={self.max_step_km:g}"
                " km: the kernel would be cut within one sigma and the likelihood"
                " flat in sigma. Raise max_step_km, or lower the upper bound of sigma."
            )
        sigma_m = sigma_km * 1000.0
        entry = self._entries.get(sigma_m)
        if entry is None:
            entry = self._new_entry(sigma_m)
            self._entries[sigma_m] = entry
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)
        else:
            self._entries.move_to_end(sigma_m)
        return entry

    def operator(self, sigma_km):
        """The forward operator for ``sigma_km`` (a ``healpix_analyse.FilterOperator``).

        With a CSR backend the tuple is not kept in the cache: this is made on every
        call from the arrays of the CSR matrix (canonical: columns sorted, duplicate
        columns summed) as **read-only views**, without copying; the indices may be
        ``int32``. Writing into them is refused, so the filter cannot be changed.
        Use :py:meth:`csr_arrays` in new code.
        """
        with self._lock:
            entry = self._entry(sigma_km)
            return _forward(entry)

    def csr_arrays(self, sigma_km):
        """``(row_offsets, column_indices, weights, n_columns)`` of the forward operator.

        Rows are targets and columns sources, as in :py:meth:`operator`. For the
        CSR backends these are read-only views of the arrays of the cached matrix
        (not copied; the indices may be ``int32``); for ``"gather"`` read-only views
        of the cached tuple. Used by the Viterbi decoder
        and by ``stuck_leaves``.
        """
        return self.operator(sigma_km)

    def transpose(self, sigma_km):
        """The transpose of :py:meth:`operator`, for the backward pass."""
        with self._lock:
            entry = self._entry(sigma_km)
            if entry.transpose is None:
                import healpix_analyse

                entry.transpose = healpix_analyse.transpose_filter_operator(
                    _forward(entry)
                )
            return entry.transpose

    @property
    def resolved_csr_backend(self) -> str:
        """The backend in use (the default, ``"scipy"``, when none was given)."""
        return self.csr_backend

    def matrix(self, sigma_km, *, transpose: bool = False):
        """What the predictor applies for ``sigma_km``.

        A ``FilterOperatorCSR`` (built once, kept in the cache; the operator tuple
        is not kept) for the ``"torch"`` and ``"scipy"`` backends; the plain operator tuple for
        ``"gather"``.
        """
        import healpix_analyse

        backend = self.csr_backend
        with self._lock:
            entry = self._entry(sigma_km)
            if backend == "gather":
                if transpose and entry.transpose is None:
                    entry.transpose = healpix_analyse.transpose_filter_operator(
                        entry.operator
                    )
                return entry.transpose if transpose else entry.operator
            attr = "csr_transpose" if transpose else "csr"
            matrix = getattr(entry, attr)
            if matrix is None:
                # the transposed matrix is built straight from the arrays of the
                # forward matrix: no transpose tuple is made and kept
                matrix = healpix_analyse.filter_operator_csr(
                    _forward(entry), backend=backend, transpose=transpose
                )
                setattr(entry, attr, matrix)
            return matrix
