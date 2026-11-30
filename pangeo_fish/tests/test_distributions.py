import numpy as np
import pytest
import xarray as xr
import xdggs  # noqa: F401
from healpix_convolution.distances import _distances
from healpix_convolution.tests.test_kernels import fit_polynomial

from pangeo_fish import distributions


class TestHealpix:
    @pytest.mark.parametrize(
        ["grid", "grid_info"],
        (
            (
                xr.Dataset(coords={"cell_ids": ("cells", np.arange(12 * 4**2))}),
                {
                    "grid_name": "healpix",
                    "resolution": 2,
                    "indexing_scheme": "ring",
                    "ellipsoid": "sphere",
                },
            ),
            (
                xr.Dataset(
                    coords={"cell_ids": ("cells", np.arange(0 * 4**3, 2 * 4**3))}
                ),
                {
                    "grid_name": "healpix",
                    "resolution": 3,
                    "indexing_scheme": "nested",
                    "ellipsoid": "sphere",
                },
            ),
        ),
    )
    @pytest.mark.parametrize(
        "pos",
        (
            xr.Dataset({"longitude": 1, "latitude": 50}),
            xr.Dataset({"longitude": 10, "latitude": 60}),
        ),
    )
    @pytest.mark.parametrize("sigma", (1e-2, 1, 5))
    def test_normal_at(self, grid, grid_info, pos, sigma):
        grid_ = grid.dggs.decode(grid_info=grid_info)
        grid_info_ = grid_.dggs.grid_info

        pdf = distributions.healpix.normal_at(grid_, pos, sigma).dggs.decode(
            grid_info=grid_info
        )

        lon = pos["longitude"].data
        lat = pos["latitude"].data
        expected_center = grid_info_.geographic2cell_ids(lon=lon, lat=lat)
        cell_ids = grid["cell_ids"].data

        center = pdf.dggs.cell_centers().reset_coords().weighted(pdf.fillna(0)).mean()
        print(center)
        print(pos)

        distances = _distances(
            np.reshape(expected_center, (1, 1)),
            np.reshape(cell_ids, (1, -1)),
            axis=-1,
            grid_info=grid_info_,
        )

        assert (pdf > 0).sum() > 5
        x = np.squeeze(distances)
        y = pdf.fillna(0).data
        polynomial = fit_polynomial(x, y, deg=2)
        actual_sigma = np.sqrt(-1 / 2 / polynomial.coef[2])

        np.testing.assert_allclose(actual_sigma, sigma)


class TestHealpixEllipsoid:
    """A grid that records no ellipsoid is WGS84 here, as in the rest of the package."""

    @staticmethod
    def _grid(ellipsoid):
        grid = xr.Dataset(coords={"cell_ids": ("cells", np.arange(2 * 4**5, 3 * 4**5))})
        info = {"grid_name": "healpix", "level": 5, "indexing_scheme": "nested"}
        if ellipsoid is not None:
            info["ellipsoid"] = ellipsoid
        return grid.dggs.decode(grid_info=info)

    POS = xr.Dataset({"longitude": 40.0, "latitude": 50.0})

    def test_missing_ellipsoid_is_wgs84_with_a_warning(self):
        from pangeo_fish.dggs import MissingEllipsoidWarning

        with pytest.warns(MissingEllipsoidWarning, match="not recorded"):
            actual = distributions.healpix._angular_distances(
                self._grid(None), self.POS
            )
        expected = distributions.healpix._angular_distances(
            self._grid("WGS84"), self.POS
        )
        np.testing.assert_array_equal(actual.data, expected.data)

    def test_recorded_sphere_is_not_the_default(self):
        sphere = distributions.healpix._angular_distances(
            self._grid("sphere"), self.POS
        )
        wgs84 = distributions.healpix._angular_distances(self._grid("WGS84"), self.POS)
        assert not np.array_equal(sphere.data, wgs84.data)

    def test_normal_at_warns_once(self):
        import warnings

        from pangeo_fish.dggs import MissingEllipsoidWarning

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            distributions.healpix.normal_at(self._grid(None), self.POS, 0.1)
        assert [w.category for w in record] == [MissingEllipsoidWarning]
