import dataclasses

import healpix_geo.nested as hgn
import healpix_geo.ring as hgr
import numpy as np
import xarray as xr
import xdggs  # noqa: F401

from pangeo_fish.dggs import canonical_ellipsoid, resolve_ellipsoid
from pangeo_fish.lengths import length_to_km


def _decoded_grid_info(grid):
    try:
        return grid.dggs.grid_info
    except ValueError as e:
        raise ValueError("invalid grid type") from e


def _grid_info(grid):
    grid_info = _decoded_grid_info(grid)
    if grid_info.ellipsoid is None:
        # xdggs would compute the geometry of a grid without an ellipsoid on a
        # sphere; the rest of the package reads it as the default ellipsoid
        grid_info = dataclasses.replace(
            grid_info, ellipsoid=resolve_ellipsoid(None, stacklevel=3)
        )
    return grid_info


def _geodesic_distances(grid, pos):
    """Geodesic distance (in metres) from the cell containing ``pos`` to every cell.

    The distance is measured from the centre of the cell that contains ``pos`` (as
    before), not from ``pos`` itself: the library gives distances between cell
    centres.  It is computed by ``healpix_geo.nested.geodesic_distances`` on the
    ellipsoid of the grid.

    Parameters
    ----------
    grid : xarray.Dataset or xarray.DataArray
        HEALPix grid decoded with ``xdggs``.
    pos : mapping
        Position with ``longitude`` and ``latitude`` (in degrees).

    Returns
    -------
    distances : xarray.DataArray
        The geodesic distance between the center of the cell containing ``pos`` and
        the center of every cell of ``grid``, in metres, along ``cells``.
    """
    grid_info = _grid_info(grid)

    lon = pos["longitude"].data
    lat = pos["latitude"].data
    coord = grid.dggs.coord.variable
    cell_ids = np.asarray(coord.data)  # type: np.ndarray
    center = np.reshape(grid_info.geographic2cell_ids(lon=lon, lat=lat), (-1,))
    center = np.asarray(center, dtype=np.uint64)
    cell_ids = cell_ids.astype(np.uint64)
    if grid_info.indexing_scheme == "ring":
        center = np.asarray(hgr.to_nested(center, grid_info.level), dtype=np.uint64)
        cell_ids = np.asarray(hgr.to_nested(cell_ids, grid_info.level), dtype=np.uint64)
    distances = hgn.geodesic_distances(
        center[:1],
        np.reshape(cell_ids, (1, -1)),
        grid_info.level,
        ellipsoid=canonical_ellipsoid(grid_info.ellipsoid),
    )

    return xr.DataArray(
        np.reshape(distances, (-1,)), dims="cells", coords={"cell_ids": coord}
    )


def normal_at(grid, pos, sigma):
    """Gaussian of the geodesic distance to ``pos``, on the cells of ``grid``.

    ``sigma`` is a length in km (a number, or a ``pint`` length); the distances come
    from healpix-geo in metres, on the ellipsoid of the grid, and no Earth radius is
    involved.  The result is normalised (it sums to 1).  A bare number below 0.1 km is
    refused (radians of earlier versions).

    On a mixed-level leaf set (coordinate ``zuniq``) the result is the probability
    *mass* of the Gaussian in each leaf, see
    :py:func:`pangeo_fish.leaf_terms.gaussian_mass_on_leaves`.
    """
    if "zuniq" in grid.coords:
        # a mixed-level leaf set: the probability mass of the Gaussian in each leaf
        from pangeo_fish.leaf_terms import gaussian_mass_on_leaves

        return gaussian_mass_on_leaves(grid, pos, sigma)

    _decoded_grid_info(grid)

    if not pos:
        return None

    sigma_m = float(length_to_km(sigma, "sigma")) * 1000.0
    distances = _geodesic_distances(grid, pos)
    pdf = np.exp(-0.5 * (distances.data / sigma_m) ** 2)
    pdf = pdf / np.sum(pdf)  # a probability: sums to 1, as before

    return distances.copy(data=np.reshape(pdf, (-1,)))
