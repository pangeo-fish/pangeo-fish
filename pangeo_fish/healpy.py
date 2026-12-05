import itertools
import json
import os
from dataclasses import dataclass, field
from functools import partial

import dask
import healpix_geo as hpg
import healpy as hp
import numba
import numpy as np
import sparse
import xarray as xr

from pangeo_fish.dggs import resolve_ellipsoid
from pangeo_fish.utils import ellipsoid_radius


def geographic_to_astronomic(lat, lon, rot):
    """transform geographic coordinates to astronomic coordinates

    Parameters
    ----------
    lat : array-like
        geographic latitude, in degrees
    lon : array-like
        geographic longitude, in degrees
    rot : list-like
        Two element list with the rotation transformation (shift?) used by the grid, in
        degrees

    Returns
    -------
    theta : array-like
        Colatitude in degrees
    phi : array-like
        Astronomic longitude in degrees
    """
    theta = 90.0 - lat - rot["lat"]
    phi = -lon + rot["lon"]

    return theta, phi


def astronomic_to_cartesian(theta, phi, dim="receiver_id"):
    """transform astronomic coordinates to cartesian coordinates

    Parameters
    ----------
    theta : DataArray
        astronomic colatitude, in degrees
    phi : DataArray
        astronomic longitude, in degrees
    dim : hashable
        Name of the dimension

    Returns
    -------
    cartesian : Dataset
        Cartesian coordinates

    See Also
    --------
    healpy.ang2vec
    """
    # TODO: try to determine `dim` automatically
    x, y, z = xr.apply_ufunc(
        hpg.lonlat_to_cartesian,
        phi,
        90 - theta,
        kwargs={"ellipsoid": "sphere"},
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[dim], [dim], [dim]],
    )
    # normalize by the radius of the sphere the coordinates were computed on, so
    # that the result is exactly a unit vector
    cartesian = xr.concat([x, y, z], dim="cartesian").assign_coords(
        cartesian=["x", "y", "z"]
    ) / ellipsoid_radius("sphere")
    return cartesian.assign_coords(cartesian=["x", "y", "z"])


# The functions of this module that build a grid or coordinates from an ``nside``
# (they take no grid data) work on a sphere: it is their explicit default. The
# functions that take the cells of a grid (``buffer_points``) follow the rule of the
# package instead: an ellipsoid that the cells do not record is WGS84 (with a
# warning), see :py:func:`pangeo_fish.dggs.resolve_ellipsoid`.
def astronomic_to_cell_ids(nside, phi, theta, ellipsoid="sphere"):
    """Compute cell ids from astronomic coordinates

    Parameters
    ----------
    nside : int
        Healpix resolution level
    phi, theta : xr.DataArray
        astronomic longitude and colatitude, in degrees

    Returns
    -------
    cell_ids : xr.DataArray
        The computed cell ids
    """
    phi_, theta_ = dask.compute(phi, theta)
    depth = int(np.log2(nside))
    print(depth)
    ellipsoid = ellipsoid

    cell_ids = xr.apply_ufunc(
        hpg.nested.lonlat_to_healpix,
        phi_,
        90 - theta_,
        depth,
        kwargs={"ellipsoid": ellipsoid},
        input_core_dims=[["x", "y"], ["x", "y"], []],
        output_core_dims=[["x", "y"]],
    )

    return cell_ids


@numba.jit(nopython=True, parallel=True)
def _compute_indices(nside):
    nstep = int(np.log2(nside))

    lidx = np.arange(nside**2)
    xx = np.zeros_like(lidx)
    yy = np.zeros_like(lidx)

    for i in range(nstep):
        p1 = 2**i
        p2 = (lidx // 4**i) % 4

        xx = xx + p1 * (p2 % 2)
        yy = yy + p1 * (p2 // 2)

    return xx, yy


def _compute_coords(nside, ellipsoid="sphere"):
    lidx = np.arange(nside**2)
    depth = int(np.log2(nside))
    lon, lat = hpg.nested.healpix_to_lonlat(lidx, depth, ellipsoid=ellipsoid)
    lon = -lon
    return lat, lon, lidx


@dataclass
class HealpyGridInfo:
    """class representing a HealPix grid

    Attributes
    ----------
    nside : int
        HealPix grid resolution
    rot : dict of str to float
        Rotation of the healpix sphere.
    coords : xr.Dataset
        Unstructured grid coordinates: latitude, longitude, cell ids.
    indices : xr.DataArray
        Indices that can be used to reorder to a flattened 2D healpy grid
    """

    nside: int

    rot: dict[str, float]

    indices: xr.DataArray = field(repr=False)
    coords: xr.Dataset = field(repr=False)

    def unstructured_to_2d(
        self, unstructured, dim="cells", keep_attrs="drop_conflicts"
    ):
        def _unstructured_to_2d(unstructured, indices, new_shape):
            if unstructured.size in (0, 1):
                return np.ones((1, 1), dtype=unstructured.dtype)

            return unstructured[..., indices].reshape(new_shape)

        new_sizes = {"x": self.nside, "y": self.nside}

        return xr.apply_ufunc(
            _unstructured_to_2d,
            unstructured,
            self.indices,
            input_core_dims=[[dim], ["cells"]],
            output_core_dims=[["x", "y"]],
            kwargs={"new_shape": tuple(new_sizes.values())},
            dask="parallelized",
            dask_gufunc_kwargs={"output_sizes": new_sizes},
            vectorize=True,
            keep_attrs=keep_attrs,
        )

    def to_xarray(self):
        attrs = {"nside": self.nside} | {f"rot_{k}": v for k, v in self.rot.items()}

        return self.coords.assign_attrs(attrs)


def concat(iterable):
    return itertools.chain.from_iterable(iterable)


def unique(iterable):
    return list(dict.fromkeys(iterable))


def _get_interp_weights_geo(lon, lat, depth, ellipsoid):
    lon = np.asarray(lon)
    lat = np.asarray(lat)
    shape = lon.shape  # original shape - can be () for a scalar

    import healpix_analyse.healpix_interp as hpa_hpi

    pix, weights = hpa_hpi.get_interp_weights(
        lon.ravel(), lat.ravel(), depth, ellipsoid=ellipsoid
    )
    # data shape
    pix = pix.reshape(shape + (4,))
    weights = weights.reshape(shape + (4,))
    pix = np.moveaxis(pix, -1, 0)
    weights = np.moveaxis(weights, -1, 0)
    return pix, weights


def _compute_weights(
    source_lat,
    source_lon,
    *,
    nside,
    rot={"lat": 0, "lon": 0},
    ellipsoid="sphere",
):
    theta = (90.0 - (source_lat - rot["lat"])) / 180.0 * np.pi
    phi = -(source_lon - rot["lon"]) / 180.0 * np.pi

    new_dim = "neighbors"
    input_core_dims = unique(concat([source_lat.dims, source_lon.dims]))
    output_core_dims = [new_dim] + input_core_dims

    pix, weights = xr.apply_ufunc(
        partial(hp.get_interp_weights, nside, nest=True),
        theta,
        phi,
        input_core_dims=[input_core_dims, input_core_dims],
        output_core_dims=[output_core_dims, output_core_dims],
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {new_dim: 4}},
    )
    pix -= nside**2 * (np.min(pix) // nside**2)

    depth = int(np.log2(nside))
    lon_for_geo = -(source_lon - rot["lon"])
    lat_for_geo = source_lat - rot["lat"]

    pix_2, weights_2 = xr.apply_ufunc(
        partial(_get_interp_weights_geo, depth=depth, ellipsoid=ellipsoid),
        lon_for_geo,
        lat_for_geo,
        input_core_dims=[input_core_dims, input_core_dims],
        output_core_dims=[output_core_dims, output_core_dims],
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {new_dim: 4}},
    )
    pix_2 -= nside**2 * (np.min(pix_2) // nside**2)
    print(pix)
    print(pix_2)
    print(weights)
    print(weights_2)
    return pix, weights


def _weights_to_sparse(weights):
    rows = weights["dst_cell_ids"]
    cols = weights["src_cell_ids"]

    # TODO: reshape such that we get a matrix of (dst_cells, nj, ni)
    sizes = {"dst_cells": weights.attrs["n_dst_cells"]} | json.loads(
        weights.attrs["src_grid_dims"]
    )

    coo = sparse.COO(
        coords=np.stack([rows.data, cols.data]),
        data=weights.weights.data,
        fill_value=0,
        shape=(weights.attrs["n_dst_cells"], weights.attrs["n_src_cells"]),
    ).reshape(tuple(sizes.values()))

    sparse_weights = xr.DataArray(
        coo,
        dims=list(sizes),
        attrs=weights.attrs,
    )

    return sparse_weights


@dataclass(repr=False)
class HealpyRegridder:
    """regrid a dataset to healpy face 0

    Parameters
    ----------
    input_grid : xr.Dataset
        The input dataset. For now, it has to have the `"latitude"` and `"longitude"` coordinates.
    output_grid : HealpyGridInfo
        The target grid, containing healpix parameters like `nside` and `rot`.
    """

    input_grid: xr.Dataset
    output_grid: HealpyGridInfo

    weights_path: str | os.PathLike | None = None

    weights: xr.Dataset = field(init=False)

    def __post_init__(self):
        coords = ["latitude", "longitude"]

        stacked_dim = "src_grid_cells"

        src_grid = self.input_grid
        src_grid_dims = unique(
            concat(src_grid.variables[coord].dims for coord in coords)
        )
        src_grid_sizes = {name: src_grid.sizes[name] for name in src_grid_dims}

        stacked_src_grid = src_grid.stack({stacked_dim: src_grid_dims}).reset_index(
            stacked_dim
        )

        dst_grid = self.output_grid.to_xarray()
        dst_grid_dims = unique(concat(dst_grid.variables[name].dims for name in coords))
        dst_grid_sizes = {name: dst_grid.sizes[name] for name in dst_grid_dims}

        src_cell_ids = xr.DataArray(
            np.arange(stacked_src_grid.sizes[stacked_dim]), dims=stacked_dim
        )

        stacked_variables = [stacked_src_grid[coord] for coord in coords]
        pix_, weights_ = _compute_weights(
            *stacked_variables,
            nside=self.output_grid.nside,
            rot=self.output_grid.rot,
        )
        _, aligned = xr.broadcast(pix_, src_cell_ids)

        self.weights = (
            xr.Dataset(
                {"dst_cell_ids": pix_, "weights": weights_, "src_cell_ids": aligned}
            )
            .set_coords(["dst_cell_ids", "src_cell_ids"])
            .stack({"ncol": ["neighbors", "src_grid_cells"]})
            .reset_index("ncol")
            .drop_vars(coords)
            .merge(dst_grid, combine_attrs="drop_conflicts")
            .assign_attrs(
                {
                    "src_grid_dims": json.dumps(src_grid_sizes),
                    "dst_grid_dims": json.dumps(dst_grid_sizes),
                    "n_src_cells": stacked_src_grid.sizes[stacked_dim],
                    "n_dst_cells": self.output_grid.nside**2,
                }
            )
        )

    def regrid_ds(self, ds):
        """regrid a dataset on the same grid as the input grid

        The regridding method is restricted to linear interpolation so far.

        Parameters
        ----------
        ds : xr.Dataset
            The input dataset.

        Returns
        -------
        regridded : xr.Dataset
            The regridded dataset
        """
        # based on https://github.com/pangeo-data/xESMF/issues/222#issuecomment-1524041837

        def _apply(da, weights, normalization):
            import opt_einsum

            # 🐵 🔧
            xr.core.duck_array_ops.einsum = opt_einsum.contract

            ans = xr.dot(
                # drop all input coords, as those would most likely be broadcast
                da.variable,
                weights,
                # This dimension will be "contracted"
                # or summmed over after multiplying by the weights
                dims=src_dims,
            )

            # 🐵 🔧 : restore back to original
            xr.core.duck_array_ops.einsum = np.einsum

            normalized = ans / normalization

            return normalized

        # construct the sparse weights matrix and pre-compute normalization factors
        weights = _weights_to_sparse(self.weights)

        src_dims = list(json.loads(weights.attrs["src_grid_dims"]))
        normalization = weights.sum(src_dims).as_numpy()

        # regrid only those variables with the source dims
        vars_with_src_dims = [
            name
            for name, array in ds.variables.items()
            if set(src_dims).issubset(array.dims) and name not in weights.coords
        ]
        regridded = ds[vars_with_src_dims].map(
            _apply,
            weights=weights.chunk(),
            normalization=normalization,
        )

        # reshape to a healpy 2d grid and assign coordinates
        coords = (
            self.output_grid.to_xarray().rename_dims({"cells": "dst_cells"}).chunk()
        )
        reshaped = (
            regridded.merge(coords, combine_attrs="drop_conflicts")
            .pipe(self.output_grid.unstructured_to_2d, dim="dst_cells")
            .set_coords(["latitude", "longitude", "cell_ids"])
        )

        # merge in other variables, but skip those that are already set
        to_drop = set(reshaped.variables) & set(ds.variables)
        merged = xr.merge(
            [ds.drop_vars(to_drop), reshaped],
            combine_attrs="drop_conflicts",
        ).drop_dims(src_dims)

        # crop all-missing rows and columns
        cropped = merged.dropna(dim="x", how="all", subset=["H0"]).dropna(
            dim="y", how="all", subset=["H0"]
        )

        return cropped


def buffer_points(
    cell_ids,
    positions,
    *,
    buffer_size,
    nside,
    sphere_radius=None,
    factor=4,
    intersect=False,
):
    """select the cells within a circular buffer around the given positions

    Parameters
    ----------
    cell_ids : xarray.DataArray
        The cell ids within the given grid. Their ``ellipsoid`` attribute is the
        ellipsoid of the grid; when it is missing, WGS84 is assumed, with a
        :py:class:`~pangeo_fish.dggs.MissingEllipsoidWarning`.
    positions : xarray.DataArray
        The positions of the points in cartesian coordinates.
    buffer_size : float
        The size of the circular buffer.
    nside : int
        The resolution of the healpix grid.
    sphere_radius : float, optional
        The radius (in meters) used to convert `buffer_size` to radians. By default,
        it is derived from the ``ellipsoid`` attribute of ``cell_ids``, see
        :py:func:`pangeo_fish.utils.ellipsoid_radius`.
    factor : int, default: 4
        The increased resolution for the buffer search.
    intersect : bool, default: False
        If `False`, select all cells where the center is within the buffer. If `True`,
        select cells which intersect the buffer.

    Returns
    -------
    masks : xarray.DataArray
        The masks for each position. The cells within the buffer are `True`, every other
        cell is set to `False`.

    See Also
    --------
    pangeo_fish.healpy.geographic_to_astronomic
    pangeo_fish.healpy.astronomic_to_cartesian
    """
    ellipsoid = resolve_ellipsoid(cell_ids.attrs.get("ellipsoid"))
    if sphere_radius is None:
        sphere_radius = ellipsoid_radius(ellipsoid)

    def _buffer_masks(cell_ids, vector, nside, radius, factor=4, intersect=False):
        radius_deg = np.degrees(radius)
        depth = int(np.log2(nside))
        # the position vectors are built from the longitude and latitude on the unit
        # sphere, so these are read back directly (the latitude is already the one
        # expected by ``healpix_geo`` on an ellipsoid)
        x, y, z = (float(v) for v in vector)
        norm = np.sqrt(x * x + y * y + z * z)
        vector_ang = [
            np.degrees(np.arctan2(y, x)),
            np.degrees(np.arcsin(np.clip(z / norm, -1.0, 1.0))),
        ]
        selected_cells, _, _ = hpg.nested.cone_coverage(
            vector_ang,
            radius_deg,
            depth,
            delta_depth=0,
            ellipsoid=ellipsoid,
            flat=True,
        )
        return np.isin(cell_ids, selected_cells, assume_unique=True)

    radius_ = buffer_size / sphere_radius

    masks = xr.apply_ufunc(
        _buffer_masks,
        cell_ids,
        positions,
        input_core_dims=[["x", "y"], ["cartesian"]],
        kwargs={
            "radius": radius_,
            "nside": nside,
            "factor": factor,
            "intersect": intersect,
        },
        output_core_dims=[["x", "y"]],
        vectorize=True,
    )

    return masks.assign_coords(cell_ids=cell_ids)
