"""Legacy conversion between radians and km, for the radians of earlier versions.

``sigma`` is a length (km per time step) and is handed in metres to the libraries
that take metres (``healpix_analyse``: ``gaussian_filter_operator(sigma_m=...)`` and
``LargeConv.from_gaussian(sigma_m=...)``), and distances between cells come from
``healpix_geo.nested.geodesic_distances`` (metres on the ellipsoid of the grid).
Nothing in pangeo-fish converts with a radius on those paths (healpix-analyse
converts metres inside, with its own cell size, in ``LargeConv.from_gaussian``).

pangeo-fish itself converts with a radius only here: the conversion of the
**radians** that earlier versions took for ``sigma``.  It serves

* the reading of parameters written before ``sigma`` was in km (``sigma_units``
  missing: :py:func:`pangeo_fish.sigma.parameters_in_km`), and
* the legacy predictors, whose backends only know radians or pixels and have no
  entry point in metres in ``healpix_analyse`` (``Gaussian1DHealpix``,
  ``UpDownGaussian1DHealpix``, ``OldUpDownGaussian1DHealpix`` and
  ``FFTGaussian1DHealpix``).  Issues #258, #259 and #270 are to retire them in
  favour of ``healpix_analyse``.

The radius is the one the earlier code used: the radius of the sphere with the same
area as the ellipsoid of the grid (6371007.18 m for WGS84).  The conversion is exact
for a sphere and an approximation on WGS84 (angles are not lengths on an
ellipsoid; the flattening is 0.3 %), which is why the earlier results are read as
they were computed and no new code should use it.
"""

import numpy as np

from pangeo_fish.lengths import KmLength
from pangeo_fish.utils import authalic_radius

__all__ = ["legacy_radius_km", "legacy_km_to_radians", "legacy_radians_to_km"]


def legacy_radius_km(ellipsoid=None) -> float:
    """The radius (km) of the radians of earlier versions on ``ellipsoid``.

    ``ellipsoid=None`` is WGS84, with a
    :py:class:`pangeo_fish.dggs.MissingEllipsoidWarning`.
    """
    return authalic_radius(ellipsoid) / 1000.0


def legacy_km_to_radians(sigma_km, ellipsoid=None):
    """Legacy: km to the radians that the legacy predictors need."""
    return np.asarray(sigma_km, dtype=float)[()] / legacy_radius_km(ellipsoid)


def legacy_radians_to_km(sigma_rad, ellipsoid=None):
    """Legacy: the radians of earlier versions to km (a scalar is trusted km)."""
    result = np.asarray(sigma_rad, dtype=float)[()] * legacy_radius_km(ellipsoid)
    if np.ndim(result) == 0:
        # trusted km: it can be passed on to create_parameters, whatever its size
        return KmLength(result)
    return result
