import numpy as np
import xarray as xr

from pangeo_fish.diff import diff_z, diff_z_numba


def test_diff_z_numba():
    """
    Test diff_z_numba with consistent input data so that it does not return np.nan.

    Model:
      depth: [0.5, 1.0, 1.5, 2.0, 2.5]
      temp:  [10, 15, 20, 25, 30]

    Tag:
      depth: [1.0, 1.5, 2.0]
      temp:  [14, 19, 24]

    diff = tag_temp - model_temp_nearest, yielding [-1, -1, -1] → mean = -1.
    """
    model_depth = np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
    model_temp = np.array([10, 15, 20, 25, 30], dtype=np.float64)
    tag_depth = np.array([1.0, 1.5, 2.0], dtype=np.float64)
    tag_temp = np.array([14, 19, 24], dtype=np.float64)
    result = diff_z_numba(model_temp, model_depth, tag_temp, tag_depth)
    expected = -1.0
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_diff_z():
    """
    Test diff_z via xr.apply_ufunc.

    Model xarray.Dataset:
      - depth: [0.5, 1.0, 1.5, 2.0, 2.5]
      - TEMP: [10, 15, 20, 25, 30]
      - dynamic_depth: same as depth
      - TEMP has units "degC"

    Tag xarray.Dataset:
      - temperature: [14, 19, 24]
      - pressure: [1.0, 1.5, 2.0]

    Expected diff is the mean of [-1, -1, -1] → -1.
    """
    depth = np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
    temp = np.array([10, 15, 20, 25, 30], dtype=np.float64)
    model = xr.Dataset(
        {
            "TEMP": ("depth", temp),
            "dynamic_depth": ("depth", depth),
        },
        coords={"depth": depth},
    )
    model["TEMP"].attrs["units"] = "degC"

    tag_temp = np.array([14, 19, 24], dtype=np.float64)
    tag_pressure = np.array([1.0, 1.5, 2.0], dtype=np.float64)
    tag = xr.Dataset(
        {
            "temperature": ("obs", tag_temp),
            "pressure": ("obs", tag_pressure),
        },
        coords={"obs": np.arange(3)},
    )

    result = diff_z(model, tag)
    expected = -1.0

    assert isinstance(result, xr.Dataset)
    assert "diff" in result
    np.testing.assert_allclose(result["diff"].values, expected, rtol=1e-5)
    assert result["diff"].attrs["units"] == "degC"


def test_diff_z_levels_above_surface_are_not_mirrored():
    """At low tide the top level can be above the surface (dynamic_depth < 0).

    It must count as the surface, not be mirrored below it: a tag at 1 m must be
    compared with the level at 1.2 m, not with the level at -1.0 m mirrored to 1.0 m.
    """
    model_depth = np.array([-1.0, 1.2, 4.0], dtype=np.float64)
    model_temp = np.array([20.0, 12.0, 10.0], dtype=np.float64)
    tag_depth = np.array([1.0], dtype=np.float64)
    tag_temp = np.array([12.5], dtype=np.float64)
    result = diff_z_numba(model_temp, model_depth, tag_temp, tag_depth)
    np.testing.assert_allclose(result, 0.5)


def test_diff_z_keeps_the_sign_of_negative_model_temperatures():
    model_depth = np.array([0.5, 10.0], dtype=np.float64)
    model_temp = np.array([-1.5, -1.0], dtype=np.float64)
    tag_depth = np.array([0.5], dtype=np.float64)
    tag_temp = np.array([-1.0], dtype=np.float64)
    result = diff_z_numba(model_temp, model_depth, tag_temp, tag_depth)
    np.testing.assert_allclose(result, 0.5)


def _outlier_case():
    import numpy as np

    model_temp = np.array([10.0, 8.0, 6.0])
    model_depth = np.array([0.0, 10.0, 20.0])
    # four records on the surface level (+0.2 each) and one on the deepest level
    # against a model that is 4 degrees colder there: an outlier of +4
    tag_depth = np.array([0.0, 0.0, 0.0, 0.0, 20.0])
    tag_temp = np.array([10.2, 10.2, 10.2, 10.2, 10.0])
    return model_temp, model_depth, tag_temp, tag_depth


def test_aggregate_mean_is_the_previous_result_and_median_resists_outliers():
    import numpy as np
    import pytest

    args = _outlier_case()
    mt, _, tt, _ = args
    per_record = np.array([*(tt[:4] - mt[0]), tt[4] - mt[2]])
    mean = diff_z_numba(*args, aggregate="mean")
    assert mean == np.mean(per_record)  # bit-identical to np.mean of the records
    assert diff_z_numba(*args) == mean  # the low-level default is unchanged
    median = diff_z_numba(*args, aggregate="median")
    assert median == pytest.approx(0.2)
    assert mean == pytest.approx(0.96)
    with pytest.raises(ValueError, match="aggregate"):
        import pangeo_fish.diff as d

        d.check_aggregate("max")


def test_diff_z_records_the_aggregate_and_defaults_to_median():
    import numpy as np
    import xarray as xr

    mt, md, tt, td = _outlier_case()
    model = xr.Dataset(
        {
            "TEMP": ("depth", mt, {"units": "degC"}),
            "dynamic_depth": ("depth", md),
        },
        coords={"depth": md},
    )
    tag = xr.Dataset({"temperature": ("obs", tt), "pressure": ("obs", td)})
    default = diff_z(model, tag)
    assert default["diff"].attrs["aggregate"] == "median"
    np.testing.assert_allclose(default["diff"].values, 0.2)
    mean = diff_z(model, tag, aggregate="mean")
    assert mean["diff"].attrs["aggregate"] == "mean"
    np.testing.assert_allclose(mean["diff"].values, 0.96)
