"""Movement kernels on a mixed-level grid, one per sigma, kept in a bounded cache.

The geometry (neighbours, distances through water, lattice correction, weights and
transpose) is computed by ``healpix_analyse``; this module only decides when to
call it and what to keep. Lengths go to the library in metres.

Two ways to build the operator of a sigma, chosen by ``max_step_km``:

* ``max_step_km`` given: the distances through water are computed once, up to that
  radius (``multiorder_water_distances``), and the operator of each sigma is made
  from them (``multiorder_filter_operator_from_distances``) with
  ``truncate = max_step_km / sigma``. The weights are the ones of a direct build.
* ``max_step_km`` not given: the kernel radius follows sigma (``truncate`` times
  sigma), so there is no radius that serves every sigma, and one direct build
  (``multiorder_filter_operator``) is made per sigma. A joint search over sigma
  therefore costs one full build per new sigma.
"""

from __future__ import annotations

import warnings
from collections import OrderedDict
from dataclasses import dataclass

import healpix_analyse
import numpy as np

from pangeo_fish.lengths import length_to_km
from pangeo_fish.mixed import ELLIPSOIDS, LeafSet

__all__ = ["MixedWaterKernels"]

LAND_HANDLING = ("lattice", "none")
SHORTEST_PATH = ("scipy", "builtin")


@dataclass
class _Entry:
    operator: object
    transpose: object = None


def _positive(value, name):
    value = float(value)
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return value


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
        ``wet_fraction`` and ``contacts`` go to the library unchanged.
    land_handling : {"lattice", "none"}, default: "lattice"
        ``"lattice"``: ``correction="lattice"`` with the blocked leaves as land
        (dry leaves are in the set). ``"none"``: no correction, dry leaves are
        absent from the set.
    shortest_path : {"scipy", "builtin"}, default: "scipy"
        The shortest path search of the library.
    max_step_km : float or pint.Quantity, optional
        Kernel radius per time step. When given, the distances are computed once
        (now) and every sigma reuses them; ``truncate`` is ignored and each sigma
        uses ``truncate = max_step_km / sigma``, so a sigma above ``max_step_km``
        gets a kernel cut within one sigma.
    truncate : float, default: 4.0
        Kernel radius in units of sigma, used when ``max_step_km`` is not given.
    ellipsoid : {"WGS84", "sphere"}, optional
        Must equal ``leaf_set.ellipsoid``. ``"sphere"`` is for regression tests
        and warns once, when the object is made.
    maxsize : int, default: 3
        Number of sigmas whose operators are kept (least recently used leaves
        first). Set it to at least the number of distinct sigmas of a run:
        with fewer, a pass over the time steps rebuilds operators.

    Notes
    -----
    What is kept: for each of the last ``maxsize`` sigmas, the operator, and its
    transpose once the backward pass asked for it (about twice the memory of the
    operator). With ``max_step_km`` the distances (one pair per leaf pair within
    the radius) are kept as long as the object lives; they are not counted in
    ``maxsize``. Nothing else is cached.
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
    ):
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
            "wet_fraction": leaf_set.wet_fraction,
            "water_contacts": leaf_set.contacts,
            "ellipsoid": leaf_set.ellipsoid,
        }
        self._entries: OrderedDict[float, _Entry] = OrderedDict()
        self._distances = None
        if self.max_step_km is not None:
            try:
                self._distances = healpix_analyse.multiorder_water_distances(
                    leaf_set.levels,
                    leaf_set.ids,
                    max_distance_m=self.max_step_km * 1000.0,
                    **self._settings,
                )
            except ValueError as error:
                raise _library_error(error) from error

    @property
    def cached_sigmas(self) -> list[float]:
        """The sigmas (km) whose operators are kept, least recently used first."""
        return [key / 1000.0 for key in self._entries]

    def _build(self, sigma_m: float):
        """The operator of one sigma: the only place that calls the library."""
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

    def _entry(self, sigma_km) -> _Entry:
        sigma_m = float(length_to_km(sigma_km, "sigma")) * 1000.0
        entry = self._entries.get(sigma_m)
        if entry is None:
            entry = _Entry(self._build(sigma_m))
            self._entries[sigma_m] = entry
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)
        else:
            self._entries.move_to_end(sigma_m)
        return entry

    def operator(self, sigma_km):
        """The forward operator for ``sigma_km`` (a ``healpix_analyse.FilterOperator``)."""
        return self._entry(sigma_km).operator

    def transpose(self, sigma_km):
        """The transpose of :py:meth:`operator`, for the backward pass."""
        entry = self._entry(sigma_km)
        if entry.transpose is None:
            entry.transpose = healpix_analyse.transpose_filter_operator(entry.operator)
        return entry.transpose
