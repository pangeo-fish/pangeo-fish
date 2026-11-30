import numpy as np
import pandas as pd
import pint
import pytest
import xarray as xr
import xdggs  # noqa: F401
from xarray import DataTree

from pangeo_fish.acoustic import emission_probability

# Set up the unit registry
ureg = pint.UnitRegistry()


@pytest.fixture
def dummy_grid():
    """
    Create a minimal DGGS grid dataset with 10 time steps.
    The dataset includes normalized probabilities, initial/final states, and a mask.
    The DGGS chain decodes the grid (Healpix) and assigns lat/lon coordinates.
    """
    num_time_steps = 5
    start_time = pd.Timestamp("2022-06-13T12:00:00")
    end_time = pd.Timestamp("2022-06-24T05:00:00")
    time = pd.date_range(start=start_time, end=end_time, periods=num_time_steps)

    level = 1
    cell_ids = np.arange(4 * 4**level, 6 * 4**level)

    mask = np.full_like(cell_ids, fill_value=True, dtype=bool)
    mask[4:6] = False

    grid_info = {
        "grid_name": "healpix",
        "level": level,
        "indexing_scheme": "nested",
        "ellipsoid": "sphere",
    }
    ds = xr.Dataset(
        coords={"cell_ids": ("cells", cell_ids, grid_info), "time": ("time", time)},
        data_vars={"mask": ("cells", mask)},
    )
    # Decode the grid using DGGS and assign lat/lon coordinates
    grid = ds.dggs.decode().dggs.assign_latlon_coords()
    return grid


@pytest.fixture
def dummy_tag():
    """
    Create a minimal tag DataTree with 4 groups:
      - dst: measured data (e.g., temperature and pressure) along time.
      - tagging_events: event information (e.g., release, fish_death).
      - stations: receiver station metadata.
      - acoustic: acoustic data with detections; the "time" coordinate is kept as a data variable.
    """
    num_time_steps = 10
    times = pd.date_range("2022-06-13T00:00:00", periods=num_time_steps)

    # --- Acoustic group ---
    # Create a dataset with a 'deployment_id' variable.
    # For example, the first 2 time steps get 28689 and the rest get 28690.
    deployment_id_data = np.concatenate(
        (np.repeat(28689, 2), np.repeat(28690, num_time_steps - 2))
    )
    acoustic_ds = xr.Dataset(
        coords={"time": ("time", times)},
        data_vars={"deployment_id": (("time",), deployment_id_data)},
    )

    # --- Tagging events group ---
    event_names = np.array(["release", "fish_death"])
    event_times = np.array(
        [pd.Timestamp("2022-06-13T11:40:30"), pd.Timestamp("2022-06-24T00:00:00")]
    )
    event_longitudes = np.array([-5.098, -5.136])
    event_latitudes = np.array([48.45, 48.43])
    tagging_events_ds = xr.Dataset(
        coords={"event_name": ("event_name", event_names)},
        data_vars={
            "time": (("event_name",), event_times),
            "longitude": (("event_name",), event_longitudes),
            "latitude": (("event_name",), event_latitudes),
        },
    )

    # --- Stations group ---
    # Create a minimal dataset with 2 stations and their metadata.
    deployment_ids = np.array([28689, 28690])
    stations_ds = xr.Dataset(
        coords={"deployment_id": ("deployment_id", deployment_ids)},
        data_vars={
            "station_name": ("deployment_id", ["station_1", "station_2"]),
            "deploy_time": (
                "deployment_id",
                [
                    pd.Timestamp("2022-06-12T12:00:00"),
                    pd.Timestamp("2022-06-12T13:00:00"),
                ],
            ),
            "deploy_longitude": ("deployment_id", [-5.1, -5.12]),
            "deploy_latitude": ("deployment_id", [48.45, 48.46]),
            "recover_time": (
                "deployment_id",
                [
                    pd.Timestamp("2022-06-20T12:00:00"),
                    pd.Timestamp("2022-06-20T13:00:00"),
                ],
            ),
            "recover_longitude": ("deployment_id", [-5.1, -5.12]),
            "recover_latitude": ("deployment_id", [48.45, 48.46]),
        },
    )

    # --- dst group ---
    # Simulate measured data (temperature and pressure) along time.
    temperature = np.random.uniform(15, 25, size=num_time_steps)
    pressure = np.random.uniform(1.0, 2.0, size=num_time_steps)
    dst_ds = xr.Dataset(
        coords={"time": ("time", times)},
        data_vars={
            "temperature": (("time",), temperature),
            "pressure": (("time",), pressure),
        },
    )

    # Assemble the groups into a DataTree
    tag = DataTree.from_dict(
        {
            "dst": dst_ds,
            "tagging_events": tagging_events_ds,
            "stations": stations_ds,
            "acoustic": acoustic_ds,
        },
        name="tag_dummy",
    )
    return tag


@pytest.mark.parametrize("cf_time", [False, True])
@pytest.mark.parametrize("detections", [False, True])
def test_emission_probability(detections, cf_time, dummy_tag, dummy_grid):
    """
    Test of the ``emission_probability`` function using small datasets (10 time steps).

    ``cf_time``: a grid whose ``time`` has CF attributes (``standard_name="time"``,
    ``axis="T"``, as in model data) makes cf_xarray list its bounds under two keys.
    """
    # Set receiver buffer size to 1000 m
    receiver_buffer = ureg.Quantity(1000, "m")
    if cf_time:
        dummy_grid["time"].attrs = {"standard_name": "time", "axis": "T"}

    dummy_grid.cell_ids.attrs["lat"] = 0
    dummy_grid.cell_ids.attrs["lon"] = 0

    if not detections:
        del dummy_tag["stations"]
        del dummy_tag["acoustic"]

    actual = emission_probability(
        tag=dummy_tag,
        grid=dummy_grid,
        buffer_size=receiver_buffer,
        nondetections="mask",
        cell_ids="keep",
        chunk_time=24,
        dims=["cells"],
    )

    if not detections:
        expected = xr.Dataset()
        xr.testing.assert_identical(actual, expected)
        return

    assert "acoustic" in actual.data_vars

    actual_ = actual.compute()
    assert actual_["acoustic"].notnull().any()


@pytest.fixture
def tag_in_grid(dummy_tag, dummy_grid):
    """The dummy tag with its two receivers put on ocean cells of the dummy grid
    (the default ones are far outside of it, so a detection gives no cell at all)."""
    dummy_grid.cell_ids.attrs["lat"] = 0
    dummy_grid.cell_ids.attrs["lon"] = 0
    ocean = np.flatnonzero(dummy_grid["mask"].values)
    lat = dummy_grid["latitude"].values[ocean[:2]]
    lon = dummy_grid["longitude"].values[ocean[:2]]
    stations = dummy_tag["stations"].to_dataset()
    stations = stations.assign(
        deploy_latitude=("deployment_id", lat),
        recover_latitude=("deployment_id", lat),
        deploy_longitude=("deployment_id", lon),
        recover_longitude=("deployment_id", lon),
    )
    dummy_tag["stations"] = xr.DataTree(stations)
    return dummy_tag


@pytest.mark.parametrize("nondetections", ["ignore", "mask"])
def test_emission_probability_evidence_flag(nondetections, tag_in_grid, dummy_grid):
    """``has_pdf_acoustic`` tells ``combine_emission_pdf(missing="neutral")`` which time
    steps carry evidence: with "mask" a non-detection is evidence (excluded cells),
    with "ignore" only a detection is."""
    actual = emission_probability(
        tag=tag_in_grid,
        grid=dummy_grid,
        buffer_size=ureg.Quantity(1000, "m"),
        nondetections=nondetections,
        cell_ids="keep",
        chunk_time=24,
        dims=["cells"],
    ).compute()

    flag = actual["has_pdf_acoustic"]
    assert flag.dims == ("time",)
    assert set(np.unique(flag.values)) <= {0, 1}
    ocean = dummy_grid["mask"].values
    acoustic = actual["acoustic"].values[:, ocean]
    detected = (flag.values == 1) if nondetections == "ignore" else None

    if nondetections == "mask":
        assert (flag == 1).all()
        # every time step has a map on the ocean cells (the receivers are in the grid)
        assert np.isfinite(acoustic).all(axis=1).all()
        return

    # at least one detection and one step without: the test must see both
    assert detected.any() and not detected.all()
    for t, has_detection in enumerate(detected):
        values = acoustic[t]
        assert np.isfinite(values).all()
        if has_detection:
            # a detection: the buffer of the receiver, not all cells alike
            assert not np.allclose(values, values[0])
        else:
            # no detection: the uniform map
            np.testing.assert_allclose(values, values[0])


def test_emission_probability_carries_only_its_own_flag(tag_in_grid, dummy_grid):
    """The flags of other terms on the grid (``has_pdf_temperature`` of the emission
    it comes from) must not end up in the acoustic dataset: saved next to a
    recomputed emission they would conflict."""
    grid = dummy_grid.assign_coords(has_pdf_temperature=("time", [1, 0, 1, 1, 1]))
    actual = emission_probability(
        tag=tag_in_grid,
        grid=grid,
        buffer_size=ureg.Quantity(1000, "m"),
        nondetections="mask",
        cell_ids="keep",
        chunk_time=24,
        dims=["cells"],
    ).compute()

    flags = [c for c in actual.coords if str(c).startswith("has_")]
    assert flags == ["has_pdf_acoustic"]

    other = grid[["mask"]].assign_coords(has_pdf_temperature=("time", [1, 1, 1, 1, 1]))
    xr.merge([other, actual])  # no MergeError


@pytest.mark.parametrize("detection_unit", ["s", "us", "ns"])
@pytest.mark.parametrize("bins_unit", ["us", "ns"])
def test_count_detections_mixed_time_units(detection_unit, bins_unit):
    """Detections are counted whatever the time units of detections and bins.

    pandas >= 3 reads CSV times as ``datetime64[us]`` while model times are
    usually ``datetime64[ns]``; the counts must not depend on that.
    """
    from pangeo_fish.acoustic import count_detections

    times = pd.to_datetime(
        ["2022-06-13T10:00:00", "2022-06-13T11:00:00", "2022-06-14T10:00:00"]
    ).as_unit(detection_unit)
    detections = xr.Dataset(
        {"deployment_id": ("time", [1, 1, 2])}, coords={"time": times}
    )
    grid = xr.Dataset(
        coords={
            "time": pd.date_range("2022-06-13", periods=2, freq="D").as_unit(bins_unit)
        }
    )
    by = grid[["time"]].cf.add_bounds(keys="time")

    actual = count_detections(detections, by=by)

    counts = actual["count"].transpose("deployment_id", "time")
    assert counts.sel(deployment_id=1).values.tolist() == [2, 0]
    assert counts.sel(deployment_id=2).values.tolist() == [0, 1]


@pytest.mark.parametrize("bins_unit", ["s", "us"])
def test_count_detections_keeps_sub_unit_times(bins_unit):
    """A detection just after a bin edge stays in the next bin when the bins
    use a coarser unit than the detections (nothing is truncated)."""
    from pangeo_fish.acoustic import count_detections

    grid = xr.Dataset(
        coords={
            "time": pd.date_range("2022-06-13T00:00", periods=3, freq="12h").as_unit(
                bins_unit
            )
        }
    )
    by = grid[["time"]].cf.add_bounds(keys="time")
    bounds = by["time_bounds"].transpose("time", ...).values
    edge = pd.Timestamp(bounds[0, 1])  # right edge of the first bin
    detections = xr.Dataset(
        {"deployment_id": ("time", [1])},
        coords={
            "time": pd.DatetimeIndex([edge + pd.Timedelta(500, "ns")]).as_unit("ns")
        },
    )

    actual = count_detections(detections, by=by)

    counts = actual["count"].transpose("deployment_id", "time").values.tolist()
    assert counts == [[0, 1, 0]]


@pytest.mark.parametrize(
    "ellipsoid",
    [
        "sphere",
        "WGS84",
        {"name": "sphere", "radius": 6370997.0},
        {
            "name": "WGS84",
            "semimajor_axis": 6378137.0,
            "inverse_flattening": 298.257223563,
        },
    ],
)
@pytest.mark.parametrize("lon, lat", [(-4.5, 48.0), (4.0, 51.4), (150.0, -33.0)])
def test_unit_vector_gives_back_the_station_coordinates(lon, lat, ellipsoid):
    """The station latitude is geodetic and must not be converted a second time.

    On WGS84 the position used to be moved about 20 km towards the pole at
    mid-latitudes. The ellipsoid may be a name or the dictionary of xdggs 0.7.
    """
    from pangeo_fish.acoustic import _unit_vector_to_lonlat

    lon_r, lat_r = np.radians(lon), np.radians(lat)
    vector = np.array(
        [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)]
    )

    actual = _unit_vector_to_lonlat(vector, ellipsoid)

    np.testing.assert_allclose(actual, (lon, lat), rtol=0, atol=1e-9)


@pytest.mark.parametrize("ellipsoid", ["sphere", "WGS84"])
def test_reception_mask_is_centred_on_the_station(ellipsoid):
    """The cells selected around a station contain the cell of the station."""
    import healpix_geo.nested as hgn

    from pangeo_fish.acoustic import deployment_reception_masks
    from pangeo_fish.helpers import to_healpix

    level = 10
    lon, lat = np.meshgrid(np.linspace(-5, -4, 60), np.linspace(47.5, 48.6, 60))
    ids = np.unique(
        hgn.lonlat_to_healpix(lon.ravel(), lat.ravel(), level, ellipsoid=ellipsoid)
    ).astype("int64")
    cell_lon, cell_lat = hgn.healpix_to_lonlat(
        ids.astype("uint64"), level, ellipsoid=ellipsoid
    )
    grid = to_healpix(
        xr.Dataset(
            coords={
                "cell_ids": (
                    "cells",
                    ids,
                    {
                        "grid_name": "healpix",
                        "level": level,
                        "indexing_scheme": "nested",
                        "ellipsoid": ellipsoid,
                    },
                ),
                "longitude": ("cells", cell_lon),
                "latitude": ("cells", cell_lat),
            }
        )
    )
    stations = xr.Dataset(
        {
            "deploy_longitude": ("deployment_id", [-4.5]),
            "deploy_latitude": ("deployment_id", [48.0]),
        },
        coords={"deployment_id": ["r1"]},
    )

    mask = deployment_reception_masks(
        stations, grid, ureg.Quantity(2000, "m"), method="keep"
    ).isel(deployment_id=0)

    selected = mask.values.astype(bool)
    station_cell = hgn.lonlat_to_healpix(
        np.array([-4.5]), np.array([48.0]), level, ellipsoid=ellipsoid
    )[0]
    assert selected.any()
    assert station_cell in ids[selected]


def _reception_inputs(ellipsoid="sphere"):
    import healpix_geo.nested as hgn

    from pangeo_fish.helpers import to_healpix

    level = 10
    lon, lat = np.meshgrid(np.linspace(-5, -4, 60), np.linspace(47.5, 48.6, 60))
    ids = np.unique(
        hgn.lonlat_to_healpix(lon.ravel(), lat.ravel(), level, ellipsoid=ellipsoid)
    ).astype("int64")
    cell_lon, cell_lat = hgn.healpix_to_lonlat(
        ids.astype("uint64"), level, ellipsoid=ellipsoid
    )
    grid = to_healpix(
        xr.Dataset(
            coords={
                "cell_ids": (
                    "cells",
                    ids,
                    {
                        "grid_name": "healpix",
                        "level": level,
                        "indexing_scheme": "nested",
                        "ellipsoid": ellipsoid,
                    },
                ),
                "longitude": ("cells", cell_lon),
                "latitude": ("cells", cell_lat),
            }
        )
    )
    stations = xr.Dataset(
        {
            "deploy_longitude": ("deployment_id", [-4.5]),
            "deploy_latitude": ("deployment_id", [48.0]),
        },
        coords={"deployment_id": ["r1"]},
    )
    return stations, grid


def test_deployment_reception_masks_defaults_to_the_model_cell_ids():
    from pint_xarray import unit_registry as ureg

    from pangeo_fish.acoustic import deployment_reception_masks

    stations, grid = _reception_inputs()

    default = deployment_reception_masks(stations, grid, ureg.Quantity(5000.0, "m"))
    keep = deployment_reception_masks(
        stations, grid, ureg.Quantity(5000.0, "m"), method="keep"
    )

    assert int(default.sum()) > 0
    xr.testing.assert_equal(default, keep)


def test_deployment_reception_masks_rejects_recompute():
    from pint_xarray import unit_registry as ureg

    from pangeo_fish.acoustic import deployment_reception_masks

    stations, grid = _reception_inputs()

    with pytest.raises(ValueError, match="recompute"):
        deployment_reception_masks(
            stations, grid, ureg.Quantity(5000.0, "m"), method="recompute"
        )


def _buffer_selection(ellipsoid, buffer_size, **kwargs):
    from pangeo_fish.acoustic import buffer_points_cells

    level = 9
    cell_ids = xr.DataArray(
        np.arange(12 * 4**level, dtype="uint64"), dims="cells", name="cell_ids"
    )
    positions = xr.DataArray([[1.0, 0.0, 0.0]], dims=["deployment_id", "cartesian"])
    masks = buffer_points_cells(
        cell_ids,
        positions,
        buffer_size=buffer_size,
        nside=2**level,
        ellipsoid=ellipsoid,
        **kwargs,
    )
    return int(masks.sum())


def test_buffer_points_cells_radius_follows_ellipsoid():
    # a larger semi-major axis means a smaller angle for the same distance
    sphere = _buffer_selection("sphere", 500_000.0)
    wgs84 = _buffer_selection("WGS84", 500_000.0)
    assert 0 < wgs84 < sphere


def test_buffer_points_cells_explicit_radius_overrides_ellipsoid():
    a = _buffer_selection("WGS84", 500_000.0, sphere_radius=6370997.0)
    b = _buffer_selection("sphere", 500_000.0)
    assert a == b


def test_astronomic_to_cartesian_is_unit_vector():
    from pangeo_fish.healpy import astronomic_to_cartesian

    theta = xr.DataArray([30.0, 75.0], dims="receiver_id")
    phi = xr.DataArray([-4.0, 12.0], dims="receiver_id")

    cartesian = astronomic_to_cartesian(theta, phi)
    norm = np.sqrt((cartesian**2).sum("cartesian"))

    np.testing.assert_allclose(norm, 1.0, rtol=1e-12)


@pytest.mark.parametrize("ellipsoid", ["sphere", "WGS84"])
def test_buffer_points_selects_the_cells_around_the_position(ellipsoid):
    import healpix_geo.nested as hgn

    from pangeo_fish.healpy import buffer_points

    level = 10
    lon, lat = np.meshgrid(np.linspace(-5, -4, 40), np.linspace(47.5, 48.6, 40))
    cell_ids = hgn.lonlat_to_healpix(
        lon.ravel(), lat.ravel(), level, ellipsoid=ellipsoid
    ).reshape(lon.shape)
    cell_ids = xr.DataArray(
        cell_ids, dims=["x", "y"], name="cell_ids", attrs={"ellipsoid": ellipsoid}
    )

    station_lon, station_lat = np.radians(-4.5), np.radians(48.0)
    positions = xr.DataArray(
        [
            [
                np.cos(station_lat) * np.cos(station_lon),
                np.cos(station_lat) * np.sin(station_lon),
                np.sin(station_lat),
            ]
        ],
        dims=["deployment_id", "cartesian"],
    )

    masks = buffer_points(
        cell_ids, positions, buffer_size=5000.0, nside=2**level
    ).squeeze("deployment_id")

    station_cell = hgn.lonlat_to_healpix(
        np.array([-4.5]), np.array([48.0]), level, ellipsoid=ellipsoid
    )[0]
    assert masks.sum() > 0
    assert station_cell in cell_ids.values[masks.values]


def test_buffer_points_cells_without_a_recorded_ellipsoid_uses_wgs84():
    from pangeo_fish.dggs import MissingEllipsoidWarning

    # no attribute on cell_ids and no ellipsoid argument: the default is WGS84, and
    # it is given explicitly to healpix_geo (which does not accept None)
    with pytest.warns(MissingEllipsoidWarning):
        default = _buffer_selection(None, 500_000.0)

    assert default == _buffer_selection("WGS84", 500_000.0)


@pytest.mark.parametrize("ellipsoid", ["wgs84", "WGS84"])
def test_buffer_points_cells_ellipsoid_name_is_case_insensitive(ellipsoid):
    assert _buffer_selection(ellipsoid, 500_000.0) == _buffer_selection(
        "WGS84", 500_000.0
    )
