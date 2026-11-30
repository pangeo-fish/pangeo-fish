# The ellipsoid of a grid

A HEALPix grid records the ellipsoid on which its cell centres are computed, in the attributes of the `cell_ids` coordinate (`ellipsoid`, next to `grid_name`, `level` and `indexing_scheme`).
`"WGS84"` gives geodetic latitudes, the latitudes of the models and of the tag positions; `"sphere"` gives the latitudes of a sphere.
On the same cell ids the two differ by up to about 20 km in latitude.

## A grid that records no ellipsoid is WGS84

Stores written before the ellipsoid was recorded have no `ellipsoid` attribute.
They were computed on a sphere.
In the whole package, a grid without an `ellipsoid` attribute is read as `"WGS84"` (`pangeo_fish.dggs.DEFAULT_ELLIPSOID`), and a `MissingEllipsoidWarning` says so:

```text
the ellipsoid of the HEALPix grid is not recorded: assuming 'WGS84'. ...
```

This holds for the acoustic buffers, the decoding, the predictors (`UpDownGaussian1DHealpix`, `FFTGaussian1DHealpix`, ...), the distances of `check_event_position`, the tide, the bathymetry and `to_healpix`.
The ellipsoid is looked up in this order: the argument `ellipsoid=` of the function, the `grid_info` of the dataset (`ds.dggs.grid_info`), the attribute of `cell_ids`, the default.
The functions of `pangeo_fish.healpy` that build coordinates from an `nside` and take no grid data (for example `astronomic_to_cell_ids`) use a sphere as their explicit default instead.

## A legacy store that was computed on a sphere

If a store without the attribute was computed on a sphere, do not let it be read as WGS84: the cells would move by up to about 20 km.
Record the ellipsoid in the `cell_ids` attributes of that store:

```python
ds["cell_ids"].attrs["ellipsoid"] = "sphere"
```

or pass `ellipsoid="sphere"` to the function that reads it.
Then the warning no longer appears and the grid is the one it was computed on.

## Reading and writing stores

Reading a store (`open_healpix_zarr`, `runstore.open_step`, ...) never records an ellipsoid: a store that has none is opened without one, as it is, with no warning.
Writing data to a run (`runstore.write_step`, `write_source`, `storage.with_dggs_metadata`) records the ellipsoid in the store.
If the data has none, WGS84 is recorded, with the `MissingEllipsoidWarning`.
So a legacy store that was computed on a sphere must be given `ellipsoid="sphere"` before it is written to a run; otherwise it is written as WGS84, for good.
Once a run records an ellipsoid, reading it again does not warn.

## Grids that must agree

The bathymetry histogram and the regridded diff, and the tide store and the total store, must be on the same grid (`level`, `indexing_scheme`, `ellipsoid`), or a `ValueError` is raised.
A store that records no ellipsoid is not the same as a store that records one, whatever it is (`"WGS84"` or `"sphere"`): the default is for data of unknown origin, it is not evidence that two grids agree.
The error says which store records nothing; record the ellipsoid in its `cell_ids` attributes (see above).
When neither store records it, both are read as WGS84, with the warning.

## Warnings

Python shows a warning once per place in the code.
In a long session, a second legacy store read from the same place does not warn again.
To see every warning, use `warnings.simplefilter("always", MissingEllipsoidWarning)`; to make a missing ellipsoid an error, use `warnings.simplefilter("error", MissingEllipsoidWarning)`.
