import numpy as np
import pytest
import xarray as xr
import xdggs  # noqa: F401

from pangeo_fish import distributions


def fit_polynomial(x, y, deg):
    """Polynomial fit of ``log(y)`` over the points where ``y > 0``."""
    mask = y > 0
    return np.polynomial.Polynomial.fit(x[mask], np.log(y[mask]), deg=deg).convert()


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
    @pytest.mark.parametrize("sigma", (100.0, 6000.0, 30000.0))  # km
    def test_normal_at(self, grid, grid_info, pos, sigma):
        grid_ = grid.dggs.decode(grid_info=grid_info)

        pdf = distributions.healpix.normal_at(grid_, pos, sigma).dggs.decode(
            grid_info=grid_info
        )

        center = pdf.dggs.cell_centers().reset_coords().weighted(pdf.fillna(0)).mean()
        print(center)
        print(pos)

        distances = distributions.healpix._geodesic_distances(grid_, pos)

        assert (pdf > 0).sum() > 5
        x = np.squeeze(distances.data) / 1000.0  # km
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
            actual = distributions.healpix._geodesic_distances(
                self._grid(None), self.POS
            )
        expected = distributions.healpix._geodesic_distances(
            self._grid("WGS84"), self.POS
        )
        np.testing.assert_array_equal(actual.data, expected.data)

    def test_recorded_sphere_is_not_the_default(self):
        sphere = distributions.healpix._geodesic_distances(
            self._grid("sphere"), self.POS
        )
        wgs84 = distributions.healpix._geodesic_distances(self._grid("WGS84"), self.POS)
        assert not np.array_equal(sphere.data, wgs84.data)

    def test_distances_match_pyproj_wgs84(self):
        """Pin the distance itself against an independent geodesic solver."""
        pyproj = pytest.importorskip("pyproj")
        grid = self._grid("WGS84")
        distances = distributions.healpix._geodesic_distances(grid, self.POS)
        centers = grid.dggs.cell_centers()
        lon = np.asarray(centers["longitude"])
        lat = np.asarray(centers["latitude"])
        # the distances start from the centre of the cell containing POS
        info = distributions.healpix._grid_info(grid)
        containing = int(info.geographic2cell_ids(lon=40.0, lat=50.0).ravel()[0])
        olon, olat = info.cell_ids2geographic(np.array([containing]))
        idx = np.linspace(0, lon.size - 1, 20).astype(int)
        _, _, expected = pyproj.Geod(ellps="WGS84").inv(
            np.full(idx.size, float(olon[0])),
            np.full(idx.size, float(olat[0])),
            lon[idx],
            lat[idx],
        )
        actual = np.squeeze(distances.data)[idx]
        np.testing.assert_allclose(actual, expected, atol=0.05)

    def test_normal_at_warns_once(self):
        import warnings

        from pangeo_fish.dggs import MissingEllipsoidWarning

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            distributions.healpix.normal_at(self._grid(None), self.POS, 1000.0)
        assert [w.category for w in record] == [MissingEllipsoidWarning]


class TestPositionWidthInKm:
    """The width of a position is km, measured with geodesic distances in metres."""

    LEVEL = 8
    POS = xr.Dataset({"longitude": 3.5, "latitude": 51.4})

    def _grid(self, ellipsoid):
        import healpix_geo.nested as hgn

        centre = hgn.lonlat_to_healpix(
            np.array([3.5]), np.array([51.4]), self.LEVEL, ellipsoid=ellipsoid
        )
        ring = np.asarray(hgn.kth_neighbourhood(centre, self.LEVEL, 30))[0]
        ids = np.unique(ring[ring >= 0].astype(np.int64))
        grid = xr.Dataset(coords={"cell_ids": ("cells", ids)})
        info = {
            "grid_name": "healpix",
            "level": self.LEVEL,
            "indexing_scheme": "nested",
            "ellipsoid": ellipsoid,
        }
        return grid.dggs.decode(grid_info=info)

    @staticmethod
    def _reference(grid, pos, sigma_km, ellipsoid):
        """Normalised Gaussian of the geodesic distances in metres (healpix-geo)."""
        import healpix_geo.nested as hgn

        info = grid.dggs.grid_info
        center = info.geographic2cell_ids(
            lon=pos["longitude"].data, lat=pos["latitude"].data
        )
        distances = hgn.geodesic_distances(
            np.reshape(center, (1,)).astype(np.uint64),
            np.reshape(grid["cell_ids"].data, (1, -1)).astype(np.uint64),
            info.level,
            ellipsoid=ellipsoid,
        )
        scaled = np.reshape(distances, (-1,)) / (sigma_km * 1000.0)
        weights = np.exp(-0.5 * scaled**2)
        return weights / weights.sum()

    @pytest.mark.parametrize("sigma_rad", [1e-3, 1e-2])
    def test_gaussian_of_geodesic_distances_on_a_sphere(self, sigma_rad):
        from pangeo_fish.hmm.legacy_radians import legacy_radians_to_km

        grid = self._grid("sphere")
        sigma_km = float(legacy_radians_to_km(sigma_rad, "sphere"))
        old = self._reference(grid, self.POS, sigma_km, "sphere")

        new = distributions.healpix.normal_at(grid, self.POS, sigma_km).data

        # compared as returned: both are probabilities
        assert new.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(new, old, atol=1e-10)

    @pytest.mark.parametrize("sigma_rad", [1e-3, 1e-2])
    def test_gaussian_of_geodesic_distances_on_wgs84(self, sigma_rad):
        from pangeo_fish.hmm.legacy_radians import legacy_radians_to_km

        grid = self._grid("WGS84")
        sigma_km = float(legacy_radians_to_km(sigma_rad, "WGS84"))
        old = self._reference(grid, self.POS, sigma_km, "WGS84")

        new = distributions.healpix.normal_at(grid, self.POS, sigma_km).data

        assert new.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(new, old, atol=1e-10)

    def test_input_rules(self):
        import pint_xarray

        ureg = pint_xarray.unit_registry
        grid = self._grid("WGS84")

        with pytest.raises(ValueError, match="radians"):
            distributions.healpix.normal_at(grid, self.POS, 1e-4)
        with pytest.raises(ValueError, match="legacy_radians_to_km"):
            distributions.healpix.normal_at(grid, self.POS, ureg.Quantity(1e-4, "rad"))
        for bad in (-1.0, float("nan")):
            with pytest.raises(ValueError, match="finite positive"):
                distributions.healpix.normal_at(grid, self.POS, bad)
        in_km = distributions.healpix.normal_at(grid, self.POS, 2.0)
        in_m = distributions.healpix.normal_at(grid, self.POS, ureg.Quantity(2000, "m"))
        np.testing.assert_array_equal(in_km.data, in_m.data)
        # a small width is fine as a pint length
        distributions.healpix.normal_at(grid, self.POS, ureg.Quantity(50, "m"))

    @pytest.mark.parametrize("sigma_km", [2.0, 50.0, 500.0, 5000.0])
    @pytest.mark.parametrize("ellipsoid", ["sphere", "WGS84"])
    def test_the_distribution_sums_to_one(self, sigma_km, ellipsoid):
        pdf = distributions.healpix.normal_at(self._grid(ellipsoid), self.POS, sigma_km)
        assert float(pdf.sum()) == pytest.approx(1.0, rel=1e-12)
        assert float(pdf.max()) <= 1.0
