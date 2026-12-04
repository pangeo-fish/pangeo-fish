import numpy as np
import pytest
import xarray as xr
import xdggs  # noqa: F401  (registers the ``dggs`` accessor)

import pangeo_fish.xarray_update  # noqa: F401  (registers the ``healpix`` accessor)

pytest.importorskip("lonboard")
healpix_geo = pytest.importorskip("healpix_geo")


def test_healpix_plot_with_latitude_longitude_coords():
    # xdggs 0.7 explore() fails on a DataArray that carries latitude/longitude
    # coordinates (xarray-contrib/xdggs#283); the accessor must drop them first.
    level = 4
    cells = np.arange(20, dtype="uint64")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(cells, level, ellipsoid="WGS84")
    attrs = {
        "grid_name": "healpix",
        "level": level,
        "indexing_scheme": "nested",
        "ellipsoid": "WGS84",
    }
    ds = xr.Dataset(
        {"acoustic": ("cells", np.linspace(0, 1, cells.size))},
        coords={
            "cell_ids": ("cells", cells, attrs),
            "latitude": ("cells", lat),
            "longitude": ("cells", lon),
        },
    )
    assert ds.healpix.plot("acoustic") is not None
