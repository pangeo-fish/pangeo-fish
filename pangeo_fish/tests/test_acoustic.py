import numpy as np
import pandas as pd
import pint
import pytest
import xarray as xr
import xdggs  # noqa: F401
from healpix_geo.nested import to_zuniq
from xarray import DataTree

from pangeo_fish.acoustic import buffer_points_cells, emission_probability

# Set up the unit registry
ureg = pint.UnitRegistry()


@pytest.fixture
def wgs84_cells():
    return xr.DataArray(np.arange(12), dims="cells", name="cell_ids")


def test_acoustic_buffer_accepts_paired_numpy_coordinates(wgs84_cells):
    lon, lat = np.array([-5.0, 40.0]), np.array([43.0, 20.0])
    kwargs = {"buffer_size": 1000, "nside": 1, "ellipsoid": "WGS84"}
    masks = buffer_points_cells(wgs84_cells, lon, lat, **kwargs)
    expected = np.stack(
        [
            buffer_points_cells(wgs84_cells, x, y, **kwargs).values
            for x, y in zip(lon, lat)
        ]
    )
    np.testing.assert_array_equal(masks.values, expected)
    assert masks.dtype == bool


@pytest.mark.parametrize("mixed", [False, True])
def test_acoustic_buffer_returns_empty_deployment_axis(wgs84_cells, mixed):
    cells = wgs84_cells
    if mixed:
        zuniq = to_zuniq(
            cells.values.astype("uint64"), np.zeros(cells.size, dtype="uint8")
        )
        cells = xr.DataArray(zuniq, dims="cells", name="zuniq")
    coordinates = xr.DataArray([], dims="deployment_id")
    masks = buffer_points_cells(
        cells, coordinates, coordinates, buffer_size=1000, nside=1, ellipsoid="WGS84"
    )
    assert masks.sizes == {"deployment_id": 0, "cells": cells.size}
    assert masks.dtype == (float if mixed else bool)


@pytest.mark.parametrize("lon, lat", [(np.nan, 43.0), (-5.0, 91.0)])
def test_acoustic_buffer_rejects_invalid_geodetic_coordinates(wgs84_cells, lon, lat):
    with pytest.raises(ValueError, match="finite longitude and latitude"):
        buffer_points_cells(
            wgs84_cells, lon, lat, buffer_size=1000, nside=1, ellipsoid="WGS84"
        )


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
    # the label convention of the time axis, which the HMM steps are made from
    return grid.assign_attrs(time_label="center")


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


def test_deployment_reception_masks_rejects_a_rotated_grid():
    from pint_xarray import unit_registry as ureg

    from pangeo_fish.acoustic import deployment_reception_masks

    stations, grid = _reception_inputs()
    grid["cell_ids"].attrs["lon"] = 10.0

    with pytest.raises(ValueError, match="rotat"):
        deployment_reception_masks(stations, grid, ureg.Quantity(5000.0, "m"))


def _buffer_selection(ellipsoid, buffer_size, **kwargs):
    from pangeo_fish.acoustic import buffer_points_cells

    level = 9
    cell_ids = xr.DataArray(
        np.arange(12 * 4**level, dtype="uint64"), dims="cells", name="cell_ids"
    )
    lon = xr.DataArray([0.0], dims="deployment_id")
    lat = xr.DataArray([0.0], dims="deployment_id")
    masks = buffer_points_cells(
        cell_ids,
        lon,
        lat,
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


# --- the detections are counted in the HMM steps [start, end) ---------------------


def _detections(times, unit="ns"):
    times = pd.DatetimeIndex(pd.to_datetime(times)).as_unit(unit)
    return xr.Dataset(
        {"deployment_id": ("time", np.ones(len(times), dtype=int))},
        coords={"time": times},
    )


def _counts(times, steps, unit="ns"):
    """Detections per step (one receiver) for the windows ``steps``."""
    from pangeo_fish.acoustic import count_detections_in_steps

    actual = count_detections_in_steps(_detections(times, unit), steps)
    return actual["count"].sel(deployment_id=1).values.tolist()


def _steps(labels, **kwargs):
    from pangeo_fish.time_steps import hmm_time_steps

    return hmm_time_steps(pd.DatetimeIndex(labels), **kwargs)


@pytest.fixture
def one_detection_tag(tag_in_grid):
    """A tag with one detection (of receiver 28689), time set by ``when``."""

    def make(when):
        acoustic = xr.Dataset(
            {"deployment_id": ("time", [28689])},
            coords={"time": pd.DatetimeIndex([when])},
        )
        tag_in_grid["acoustic"] = xr.DataTree(acoustic)
        return tag_in_grid

    return make


def _daily_grid(dummy_grid, start="2022-06-01", periods=3, **attrs):
    time = pd.date_range(start, periods=periods, freq="D")
    grid = dummy_grid.isel(time=slice(0, 0)).reindex(time=time)
    return grid.assign_attrs(attrs or {"time_label": "start"})


def test_acoustic_detection_is_in_the_day_it_falls_in(one_detection_tag, dummy_grid):
    """Daily steps labelled at the start of the day: a detection at 20:00 on 1 June
    is in the step of 1 June (the midpoint bins put it in the step of 2 June, half a
    day off the temperature, the depth and the tide)."""
    grid = _daily_grid(dummy_grid)
    actual = emission_probability(
        tag=one_detection_tag("2022-06-01T20:00:00"),
        grid=grid,
        buffer_size=ureg.Quantity(1000, "m"),
        nondetections="ignore",
        dims=["cells"],
    )
    assert actual["has_pdf_acoustic"].values.tolist() == [1, 0, 0]


@pytest.mark.parametrize(
    "when, expected",
    [
        ("2022-06-01T00:00:00", [1, 0, 0]),  # the start of a step is in that step
        ("2022-06-01T23:59:59", [1, 0, 0]),
        ("2022-06-02T00:00:00", [0, 1, 0]),  # the end of a step is in the next
        ("2022-06-03T23:00:00", [0, 0, 1]),
        ("2022-05-31T23:59:59", [0, 0, 0]),  # before the first start: not counted
        ("2022-06-04T00:00:00", [0, 0, 0]),  # at the last end: not counted
    ],
)
def test_acoustic_daily_boundaries(when, expected):
    steps = _steps(pd.date_range("2022-06-01", periods=3, freq="D"), time_label="start")
    assert _counts([when], steps) == expected


def test_acoustic_hourly_steps():
    """Hourly steps (``hmm_time_step="1h"``): 30 minutes off with the midpoint bins."""
    steps = _steps(
        pd.date_range("2022-06-01", periods=3, freq="D"),
        time_label="start",
        hmm_time_step="1h",
    )
    when = ["2022-06-01T10:40:00", "2022-06-01T11:00:00", "2022-06-01T11:10:00"]
    counts = np.asarray(_counts(when, steps))
    assert counts.sum() == 3
    assert counts[10] == 1 and counts[11] == 2


def test_acoustic_explicit_time_bnds_are_not_midpoints(one_detection_tag, dummy_grid):
    """Explicit windows win over the label convention, in the grid or as argument."""
    labels = pd.to_datetime(
        ["2022-06-01T00:00", "2022-06-01T06:00", "2022-06-02T00:00"]
    )
    bnds = np.stack([labels, labels[1:].append(labels[-1:] + pd.Timedelta("24h"))], 1)
    # windows [0h, 6h), [6h, 24h), [24h, 48h): not the midpoints of the labels
    steps = _steps(labels, time_bnds=bnds)
    assert _counts(["2022-06-01T05:00:00"], steps) == [1, 0, 0]
    assert _counts(["2022-06-01T23:00:00"], steps) == [0, 1, 0]

    grid = dummy_grid.isel(time=slice(0, 0)).reindex(time=labels)
    kwargs = dict(
        buffer_size=ureg.Quantity(1000, "m"), nondetections="ignore", dims=["cells"]
    )
    tag = one_detection_tag("2022-06-01T23:00:00")
    as_arg = emission_probability(
        tag=tag, grid=grid.assign_attrs(time_label="start"), time_bnds=bnds, **kwargs
    )
    in_grid = emission_probability(
        tag=tag,
        grid=grid.assign_coords(time_bnds=(("time", "bounds"), bnds)),
        **kwargs,
    )
    assert as_arg["has_pdf_acoustic"].values.tolist() == [0, 1, 0]
    assert in_grid["has_pdf_acoustic"].values.tolist() == [0, 1, 0]


@pytest.mark.parametrize("detection_unit", ["s", "us", "ns"])
@pytest.mark.parametrize("label_unit", ["us", "ns"])
def test_acoustic_steps_with_mixed_time_units(detection_unit, label_unit):
    labels = pd.date_range("2022-06-01", periods=3, freq="D").as_unit(label_unit)
    steps = _steps(labels, time_label="start")
    when = ["2022-06-01T20:00:00", "2022-06-02T00:00:00", "2022-06-02T00:00:01"]
    assert _counts(when, steps, detection_unit) == [1, 2, 0]


def test_acoustic_windows_are_those_of_the_temperature_term():
    """The acoustic term counts the records of a step like ``compute_diff`` places the
    tag records (``reshape_by_steps``) in it, for the same model dataset."""
    from pangeo_fish.acoustic import _acoustic_steps
    from pangeo_fish.time_steps import hmm_time_steps, reshape_by_steps

    rng = np.random.default_rng(0)
    model = xr.Dataset(
        coords={"time": pd.date_range("2022-06-01", periods=4, freq="D")},
        attrs={"time_label": "start"},
    )
    seconds = np.sort(rng.integers(0, 4 * 24 * 3600, 200))
    times = pd.Timestamp("2022-06-01") + pd.to_timedelta(seconds, unit="s")
    log = xr.Dataset({"x": ("time", np.ones(times.size))}, coords={"time": times})

    def temperature(steps):
        return reshape_by_steps(log, steps)["x"].notnull().sum("obs").values.tolist()

    # the model windows (daily), and the 6 h steps cut in them
    for hmm_time_step in (None, "6h"):
        steps = hmm_time_steps(model, hmm_time_step=hmm_time_step)
        assert _counts(times, steps) == temperature(steps)
    # the windows the acoustic term takes from the dataset are the same ones
    ours = _acoustic_steps(model)
    theirs = hmm_time_steps(model)
    np.testing.assert_array_equal(ours["time_bnds"].values, theirs["time_bnds"].values)


def test_compute_acoustic_pdf_uses_the_windows_of_the_emission(
    one_detection_tag, dummy_grid
):
    """The windows recorded on the emission dataset (``time_bnds``) are the ones used,
    although ``compute_acoustic_pdf`` selects variables of the emission."""
    from pangeo_fish.helpers import compute_acoustic_pdf

    labels = pd.to_datetime(
        ["2022-06-01T00:00", "2022-06-01T06:00", "2022-06-02T00:00"]
    )
    bnds = np.stack([labels, labels[1:].append(labels[-1:] + pd.Timedelta("24h"))], 1)
    grid = dummy_grid.isel(time=slice(0, 0)).reindex(time=labels)
    # no label convention here: only the windows tell where the detection is
    emission = grid.assign_attrs(time_label="").assign_coords(
        time_bnds=(("time", "bounds"), bnds)
    )
    emission["cell_ids"].attrs.update(
        level=1, indexing_scheme="nested", ellipsoid="sphere"
    )
    kwargs = dict(
        emission_ds=emission,
        receiver_buffer=ureg.Quantity(1000, "m"),
        ellipsoid="sphere",
    )
    early, _ = compute_acoustic_pdf(
        tag=one_detection_tag("2022-06-01T05:00:00"), **kwargs
    )
    late, _ = compute_acoustic_pdf(
        tag=one_detection_tag("2022-06-01T23:00:00"), **kwargs
    )

    # a detection puts all the mass on the cell of the receiver; the midpoints of the
    # labels (3 h, 15 h) would move these two detections to the next step
    def detected(pdf):
        return (pdf["acoustic"].max("cells") == 1).values.tolist()

    assert detected(early) == [True, False, False]
    assert detected(late) == [False, True, False]


def test_acoustic_without_a_label_convention_raises(one_detection_tag, dummy_grid):
    """As for the other terms, nothing is guessed: no ``time_bnds`` and no label."""
    from pangeo_fish.time_steps import TimeStepError

    grid = dummy_grid.assign_attrs(time_label="")
    with pytest.raises(TimeStepError):
        emission_probability(
            tag=one_detection_tag("2022-06-13T20:00:00"),
            grid=grid,
            buffer_size=ureg.Quantity(1000, "m"),
        )


def test_acoustic_windows_with_gaps_count_like_the_other_terms():
    """Explicit windows need not touch: a detection in a gap is in no step (the bins
    of flox put it in the previous step)."""
    from pangeo_fish.time_steps import reshape_by_steps

    starts = pd.to_datetime("2022-06-01") + pd.to_timedelta([0, 24, 48, 72], unit="h")
    bnds = np.stack([starts, starts + pd.Timedelta("12h")], axis=1)
    steps = _steps(starts, time_bnds=bnds)
    hours = np.arange(0, 96, dtype=float) + 0.5
    when = pd.Timestamp("2022-06-01") + pd.to_timedelta(hours, unit="h")
    expected = [
        int(((when >= a) & (when < b)).sum()) for a, b in zip(bnds[:, 0], bnds[:, 1])
    ]
    assert expected == [12, 12, 12, 12]
    assert _counts(when, steps) == expected
    log = xr.Dataset({"x": ("time", np.ones(when.size))}, coords={"time": when})
    in_temperature = reshape_by_steps(log, steps)["x"].notnull().sum("obs")
    assert in_temperature.values.tolist() == expected


def test_acoustic_overlapping_windows_are_refused_like_the_other_terms():
    from pangeo_fish.time_steps import TimeStepError

    starts = pd.to_datetime(["2022-06-01", "2022-06-02"])
    bnds = np.stack([starts, starts + pd.Timedelta("36h")], axis=1)
    with pytest.raises(TimeStepError, match="overlap"):
        _steps(starts, time_bnds=bnds)


def test_acoustic_error_without_windows_says_how_to_proceed(
    one_detection_tag, dummy_grid
):
    from pangeo_fish.time_steps import TimeStepError

    grid = dummy_grid.assign_attrs(time_label="")
    with pytest.raises(TimeStepError, match="time_label='legacy'"):
        emission_probability(
            tag=one_detection_tag("2022-06-13T20:00:00"),
            grid=grid,
            buffer_size=ureg.Quantity(1000, "m"),
        )


def test_acoustic_legacy_gives_the_old_bins(one_detection_tag, dummy_grid):
    """``time_label="legacy"`` (argument or attribute of the grid) is accepted by the
    three entry points and puts a detection at 20:00 in the next day, as before; it
    ignores ``time_bnds``, as ``hmm_time_steps`` does."""
    from pangeo_fish.acoustic import create_masked_fill_map

    grid = _daily_grid(dummy_grid)
    tag = one_detection_tag("2022-06-01T20:00:00")
    kwargs = dict(
        buffer_size=ureg.Quantity(1000, "m"), nondetections="ignore", dims=["cells"]
    )
    by_argument = emission_probability(
        tag=tag, grid=grid.assign_attrs(time_label=""), time_label="legacy", **kwargs
    )
    by_attribute = emission_probability(
        tag=tag, grid=grid.assign_attrs(time_label="legacy"), **kwargs
    )
    with_bounds = emission_probability(
        tag=tag,
        grid=grid.assign_coords(
            time_bnds=(
                ("time", "bounds"),
                np.stack([grid["time"].values, grid["time"].values], 1)
                + np.array([0, 1], dtype="timedelta64[D]"),
            )
        ),
        time_label="legacy",
        **kwargs,
    )
    for out in (by_argument, by_attribute, with_bounds):
        assert out["has_pdf_acoustic"].values.tolist() == [0, 1, 0]

    maps = xr.DataArray(
        np.ones((2, 1, dummy_grid.sizes["cells"]), dtype=bool),
        dims=("deployment_id", "time", "cells"),
        coords={"deployment_id": [28689, 28690]},
    ).isel(time=0, drop=True)
    for extra in ({"time_label": "legacy"}, {"time_label": "start"}):
        fill = create_masked_fill_map(
            tag,
            grid.assign_attrs(time_label=""),
            maps,
            dims=["cells"],
            **extra,
        )
        assert fill["time"].size == 3
