"""Keep the two maintained demos comparable and safe to parameterize."""

import importlib.util
import json
import warnings
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from ci.demo_configuration import (
    CHECK_CELL,
    DEFAULT_TAG_SOURCE,
    TAG_SOURCES,
    demo_settings,
    tag_source_parameters,
)
from pangeo_fish import demo as demo_module
from pangeo_fish.demo import CHOICES, DemoConfig, DemoRun, describe_choices

ROOT = Path(__file__).resolve().parents[2]


def load_demo(name):
    return json.loads(
        (ROOT / "notebooks" / f"pangeo-fish-{name}-demo.ipynb").read_text()
    )


def test_common_defaults_are_identical():
    base, _ = demo_settings(load_demo("base"))
    complete, _ = demo_settings(load_demo("complete"))
    assert base.pop("scratch_root") == "./test/wgs84/level11"
    assert complete.pop("scratch_root") == "./test/wgs84"
    # settings that mean nothing are not parameters
    assert "relative_depth_threshold" not in base | complete
    assert complete.pop("tide_method") == "healpix"
    assert complete.pop("tide_model") == "tpxo9"
    assert complete.pop("tide_model_source") is None
    assert complete.pop("tide_constants_store") is None
    assert complete.pop("tide_s3_endpoint") is None
    assert complete.pop("tide_constituents") is None
    assert complete.pop("tide_sigma_m") == 2.0
    assert complete.pop("tide_min_samples") == 6
    assert complete.pop("tide_harmonic_kwargs") is None
    assert complete.pop("bathy_url") == DemoConfig("complete").bathy_url
    assert complete.pop("bathy_storage_options") is None
    assert base == complete
    assert base["ellipsoid"] == "WGS84"
    assert base["bbox"] == {"latitude": [47.8, 49.2], "longitude": [-6.2, -3.8]}
    assert base["refinement_level"] == 11
    assert base["conv_method"] == "HealpixAnalyseConv"
    assert base["land_barrier"] is False
    assert base["tolerance_km"] == 0.006371  # km (1e-6 rad before)
    assert base["initial_std_km"] == base["recapture_std_km"] == 0.6371  # km (1e-4 rad)
    assert base["track_modes"] == ["viterbi_healpix", "mode", "mean"]
    assert base["comparison_track_modes"] == ["mode", "mean"]


@pytest.mark.parametrize("name", ["base", "complete"])
def test_public_tag_override_retains_defaults_and_source(name):
    notebook = load_demo(name)
    original = json.dumps(notebook)
    defaults, _ = demo_settings(notebook)
    settings, overrides = demo_settings(notebook, "A18828")
    assert overrides == {"tag_name": "A18828"}
    assert settings == defaults | overrides
    assert json.dumps(notebook) == original
    cells = notebook["cells"]
    index = next(
        i
        for i, c in enumerate(cells)
        if "parameters" in c.get("metadata", {}).get("tags", [])
    )
    assert "derived-settings" in cells[index + 1]["metadata"]["tags"]
    assert "target_root =" in "".join(cells[index + 2]["source"])


def test_unknown_tag_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        demo_settings({"cells": []}, "unknown")


def test_ambiguous_parameters_are_rejected():
    notebook = load_demo("base")
    cell = next(
        c
        for c in notebook["cells"]
        if "parameters" in c.get("metadata", {}).get("tags", [])
    )
    notebook["cells"].append(cell)
    with pytest.raises(ValueError, match="exactly one"):
        demo_settings(notebook)


@pytest.mark.parametrize("name", ["base", "complete"])
@pytest.mark.parametrize("source", sorted(TAG_SOURCES))
def test_tag_sources_only_override_tag_parameters(name, source):
    defaults, _ = demo_settings(load_demo(name))
    overrides = tag_source_parameters(source)
    assert set(overrides) <= {"tag_root", "tag_storage_options"}
    assert set(overrides) <= set(defaults)


def test_default_tag_source_is_used_when_none_is_given():
    assert DEFAULT_TAG_SOURCE in TAG_SOURCES
    assert tag_source_parameters() == tag_source_parameters(DEFAULT_TAG_SOURCE)
    assert tag_source_parameters("") == tag_source_parameters(DEFAULT_TAG_SOURCE)


def test_unknown_tag_source_is_rejected():
    with pytest.raises(ValueError, match="Unknown tag source"):
        tag_source_parameters("elsewhere")


# ---------------------------------------------------------------------------
# Choices, YAML presets and the batch runner


@pytest.fixture
def with_pyfes(monkeypatch):
    """Let validate() pass its pyfes check where pyfes is not installed."""
    monkeypatch.setattr(demo_module, "find_spec", lambda name: object())


def load_yaml(name):
    return yaml.safe_load((ROOT / "notebooks" / f"{name}.yaml").read_text())


@pytest.mark.parametrize(
    "setting, value",
    [
        ("variant", "full"),
        ("conv_method", "Gaussian"),
        ("score", "backward"),
        ("sigma_split", "three"),
        ("sigma_search", "greedy"),
        ("copernicus_model_name", "not-a-model"),
        ("time_label", "middle"),
        ("track_modes", ["mode", "median"]),
        ("additional_track_quantities", ["speed", "heading"]),
    ],
)
def test_bad_choice_is_refused_with_the_allowed_values(setting, value):
    with pytest.raises(ValueError) as error:
        DemoConfig(**{"variant": "base", setting: value}).validate()
    message = str(error.value)
    key = "track_modes" if setting == "track_modes" else setting
    assert key in message
    assert all(allowed in message for allowed in CHOICES[key])


def test_bad_tide_choice_is_refused_with_the_allowed_values(with_pyfes):
    with pytest.raises(ValueError) as error:
        DemoConfig("complete", tide_method="fourier").validate()
    assert all(allowed in str(error.value) for allowed in CHOICES["tide_method"])


def test_reference_url_skips_the_copernicus_model_choice():
    DemoConfig(
        "base", ref_url="s3://bucket/model", copernicus_model_name="x"
    ).validate()


def test_virtual_chunks_need_a_reference_url():
    DemoConfig(
        "base", ref_url="s3://bucket/model", virtual_chunks={"marc": None}
    ).validate()
    with pytest.raises(ValueError, match="needs ref_url"):
        DemoConfig("base", virtual_chunks={"marc": None}).validate()


def test_virtual_chunks_reach_load_model(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        "pangeo_fish.helpers.load_model", lambda **kw: seen.update(kw) or "model"
    )
    run = DemoRun(
        DemoConfig("base", ref_url="s3://bucket/model", virtual_chunks={"marc": None})
    )
    tag_log = xr.Dataset({"pressure": ("time", [1.0, 2.0])})
    assert run.load_model(tag_log, slice(None)) == "model"
    assert seen["virtual_chunks"] == {"marc": None}


def test_time_label_default_is_the_one_of_the_library():
    import inspect

    from pangeo_fish import helpers

    default = DemoConfig("base").time_label
    assert default == "auto"
    for function in (helpers.load_model, helpers.compute_diff):
        assert inspect.signature(function).parameters["time_label"].default == default
    # the same values as the library functions accept
    assert set(CHOICES["time_label"]) == {"auto", "start", "center", "end", "legacy"}


@pytest.mark.parametrize("label", ["auto", "start", "center", "end", "legacy"])
def test_time_label_reaches_load_model_and_compute_diff(monkeypatch, label):
    seen = {}

    def fake_load_model(**kwargs):
        seen["load_model"] = kwargs
        return "model"

    def fake_compute_diff(**kwargs):
        seen["compute_diff"] = kwargs
        return xr.Dataset(), None

    monkeypatch.setattr("pangeo_fish.helpers.load_model", fake_load_model)
    monkeypatch.setattr("pangeo_fish.helpers.compute_diff", fake_compute_diff)
    run = DemoRun(DemoConfig("base", time_label=label))
    tag_log = xr.Dataset({"pressure": ("time", [1.0, 2.0])})
    run.load_model(tag_log, slice(None))
    run.temperature_difference("model", tag_log)
    assert seen["load_model"]["time_label"] == label
    assert seen["compute_diff"]["time_label"] == label


def test_time_label_must_be_one_of_the_library_values():
    for label in ("start", "center", "end", "legacy", "auto"):
        DemoConfig("base", time_label=label).validate()
    for label in ("middle", "Start", None):
        with pytest.raises(ValueError, match="time_label"):
            DemoConfig("base", time_label=label).validate()
    # also with a stored model, which has no copernicus_model_name choice
    with pytest.raises(ValueError, match="time_label"):
        DemoConfig("base", ref_url="s3://bucket/model", time_label="x").validate()


def _daily_model(start="2022-01-01", periods=4, **attrs):
    time = pd.date_range(start, periods=periods, freq="D")
    return xr.Dataset(coords={"time": time}, attrs=attrs)


def _failing_compute_diff(model):
    """The error the library raises for ``model`` (no verified label, no bounds)."""
    from pangeo_fish.time_steps import hmm_time_steps

    def fail(**kwargs):
        hmm_time_steps(model, time_label=kwargs["time_label"])

    return fail


def test_unverified_product_error_asks_for_time_label(monkeypatch):
    from pangeo_fish.time_steps import TimeStepError

    name = "cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m"
    model = _daily_model(copernicus_model_name=name)
    monkeypatch.setattr(
        "pangeo_fish.helpers.compute_diff", _failing_compute_diff(model)
    )
    tag_log = xr.Dataset({"pressure": ("time", [1.0, 2.0])})
    run = DemoRun(DemoConfig("base", copernicus_model_name=name))
    with pytest.raises(TimeStepError, match="set time_label") as error:
        run.temperature_difference(model, tag_log)
    assert name in str(error.value)
    assert isinstance(error.value.__cause__, TimeStepError)
    # an explicit label that fails is not rewritten
    run = DemoRun(DemoConfig("base", time_label="start"))
    monkeypatch.setattr(
        "pangeo_fish.helpers.compute_diff",
        lambda **kw: _daily_steps_error(),
    )
    with pytest.raises(TimeStepError) as error:
        run.temperature_difference(model, tag_log)
    assert "set time_label" not in str(error.value)


def _daily_steps_error():
    from pangeo_fish.time_steps import hmm_time_steps

    # a single time: the step cannot be inferred (not a question of the label)
    hmm_time_steps(np.array(["2022-01-01"], dtype="datetime64[ns]"), time_label="start")


def test_other_time_step_errors_are_not_rewritten(monkeypatch):
    from pangeo_fish.time_steps import TimeStepError

    def fail(**kwargs):
        raise TimeStepError("the time axis must be increasing: give time_bnds")

    monkeypatch.setattr("pangeo_fish.helpers.compute_diff", fail)
    run = DemoRun(DemoConfig("base"))
    with pytest.raises(TimeStepError) as error:
        run.temperature_difference("model", xr.Dataset())
    assert str(error.value) == "the time axis must be increasing: give time_bnds"
    assert error.value.__cause__ is None


@pytest.fixture
def bathymetry_observations(monkeypatch):
    """The observations that the bathymetry term receives, per ``time_label``."""
    seen = {}

    def fake(histogram, observations, target_root, batch_size):
        seen["observations"] = observations
        return xr.DataArray(
            np.ones((observations.sizes["time"], 2)),
            dims=("time", "cells"),
            coords={"time": observations["time"]},
        )

    monkeypatch.setattr("pangeo_fish.bathy.batch_compute_pdf_bathy", fake)
    return seen


@pytest.mark.parametrize("label", ["start", "center"])
def test_bathymetry_uses_the_time_steps_of_the_temperature_term(
    bathymetry_observations, label
):
    from pangeo_fish.time_steps import hmm_time_steps, reshape_by_steps

    model = _daily_model()
    times = pd.to_datetime(["2022-01-01 20:00", "2022-01-03 05:00"])
    tag_log = xr.Dataset({"pressure": ("time", [10.0, 20.0])}, coords={"time": times})
    run = DemoRun(DemoConfig("base", time_label=label))
    run.bathymetry(None, model, tag_log)
    observations = bathymetry_observations["observations"]
    # the windows of compute_diff: hmm_time_steps of the model with the label
    expected = reshape_by_steps(tag_log, hmm_time_steps(model, time_label=label)).chunk(
        {"time": 1}
    )
    xr.testing.assert_equal(observations, expected)
    kept = observations["pressure"].max("obs").dropna("time")
    by_label = {str(t)[:10]: float(p) for t, p in zip(kept["time"].values, kept.values)}
    if label == "start":
        # a label at 00:00 starts its day: 20:00 is in the step of that day
        assert by_label == {"2022-01-01": 10.0, "2022-01-03": 20.0}
    else:
        # the label is the middle of [t - 12 h, t + 12 h): 20:00 belongs to the next one
        assert by_label == {"2022-01-02": 10.0, "2022-01-03": 20.0}


def test_bathymetry_asks_for_time_label_like_the_temperature_term(
    bathymetry_observations,
):
    from pangeo_fish.time_steps import TimeStepError

    run = DemoRun(DemoConfig("base"))
    tag_log = xr.Dataset({"pressure": ("time", [1.0])}, coords={"time": [0]})
    with pytest.raises(TimeStepError, match="set time_label"):
        run.bathymetry(None, _daily_model(), tag_log)


def test_final_position_with_tide_behaviour_is_refused(with_pyfes):
    config = DemoConfig("complete", score="final_position")
    assert config.sigma_split == "tide_behaviour"
    with pytest.raises(ValueError, match="sigma_split: none"):
        config.validate()


def test_tide_behaviour_needs_tide(with_pyfes):
    with pytest.raises(ValueError, match="needs use_tide"):
        DemoConfig("complete", use_tide=False, sigma_split="tide_behaviour").validate()


def test_base_has_no_bathymetry_or_tide():
    assert not DemoConfig("base").use_bathymetry
    assert not DemoConfig("base").use_tide
    assert DemoConfig("base").sigma_split == "none"
    with pytest.raises(ValueError, match="Base has no bathymetry or tide"):
        DemoConfig("base", use_tide=True).validate()
    with pytest.raises(ValueError, match="Base has no bathymetry or tide"):
        DemoConfig("base", use_bathymetry=True).validate()


def test_variant_defaults_of_the_evidence_switches():
    complete = DemoConfig("complete")
    assert (complete.use_bathymetry, complete.use_tide) == (True, True)
    assert complete.sigma_split == "tide_behaviour"
    assert DemoConfig("complete", use_tide=False).sigma_split == "none"


@pytest.mark.parametrize("value", [0, -0.1, 1.5])
def test_slow_speed_fraction_must_be_in_zero_one(value):
    with pytest.raises(ValueError, match="slow_speed_fraction"):
        DemoConfig("base", slow_speed_fraction=value).validate()


def test_min_track_points_must_be_positive():
    with pytest.raises(ValueError, match="min_track_points"):
        DemoConfig("base", min_track_points=0).validate()


def test_experiment_name_follows_the_evidence_and_the_choices(with_pyfes):
    default = DemoRun(DemoConfig("complete")).experiment
    assert "tide" in default and "bathy" in default
    assert "onesigma" not in default and "Conv" not in default
    no_tide = DemoRun(DemoConfig("complete", use_tide=False)).experiment
    assert "tide" not in no_tide and "bathy" in no_tide
    one_sigma = DemoRun(DemoConfig("complete", sigma_split="none")).experiment
    assert "tide" in one_sigma and one_sigma != default
    final = DemoRun(
        DemoConfig("base", score="final_position", conv_method="LargeHealpixConv")
    ).experiment
    assert "finalpos" in final and "LargeHealpixConv" in final
    # the default method (FFTConv) adds no suffix, any other one does
    assert "Conv" not in DemoRun(DemoConfig("base")).experiment
    assert "Conv" not in DemoRun(DemoConfig("base", conv_method="FFTConv")).experiment
    assert DemoRun(
        DemoConfig("base", conv_method="HealpixAnalyseConv")
    ).experiment.endswith("_HealpixAnalyseConv")
    barrier = DemoRun(
        DemoConfig("base", conv_method="HealpixAnalyseConv", land_barrier=True)
    ).experiment
    assert barrier.endswith("_landbarrier_HealpixAnalyseConv")
    assert DemoRun(DemoConfig("base", experiment="mine")).experiment == "mine"


@pytest.fixture
def optimize_calls(monkeypatch):
    """Replace the HMM by a recorder: nothing is computed."""
    from pangeo_fish import helpers, runstore

    calls = []

    def fake_optimize_pdf(**kwargs):
        calls.append(kwargs)
        if kwargs["multivariate"] or kwargs["target_root"].endswith("two_sigma"):
            return {"sigma": 1}, xr.Dataset(attrs={"sigma_bounds": "x"})
        return {"sigma": 1}

    monkeypatch.setattr(helpers, "optimize_pdf", fake_optimize_pdf)
    monkeypatch.setattr(runstore, "write_step", lambda *args, **kwargs: None)
    monkeypatch.setattr(runstore, "write_resampling_info", lambda *a, **k: None)
    return calls


@pytest.fixture
def emission():
    time = xr.date_range("2022-06-01", periods=4, freq="D", use_cftime=False)
    return xr.Dataset(coords={"time": time})


def test_final_position_passes_final_true_to_optimize_pdf(optimize_calls, emission):
    config = DemoConfig("base", score="final_position", conv_method="LargeHealpixConv")
    config.validate()
    DemoRun(config).fit(emission)
    (call,) = optimize_calls
    assert call["final"] is True
    assert call["conv_method"] == "LargeHealpixConv"
    assert call["multivariate"] is False


def test_default_convolution_is_fftconv_like_optimize_pdf_and_the_docs():
    import inspect

    from pangeo_fish import helpers

    assert DemoConfig("base").conv_method == "FFTConv"
    assert (
        inspect.signature(helpers.optimize_pdf).parameters["conv_method"].default
        == DemoConfig("base").conv_method
    )
    methods = CHOICES["conv_method"]
    assert set(methods) == {
        "HealpixAnalyseConv",
        "HealpixAnalyseLargeConv",
        "FFTConv",
        "LargeHealpixConv",
    }
    assert [m for m, text in methods.items() if "(default)" in text] == ["FFTConv"]
    # the two that convert sigma to radians say so, and say they call healpix-analyse
    converted = [m for m, text in methods.items() if "legacy conversion" in text]
    assert converted == ["FFTConv", "LargeHealpixConv"]
    assert all("healpix-analyse" in methods[m] for m in converted)
    assert not any(text.startswith("legacy") for text in methods.values())
    assert "WGS84-correct" in methods["HealpixAnalyseConv"]


def test_forward_score_is_the_default(optimize_calls, emission):
    DemoRun(DemoConfig("base")).fit(emission)
    (call,) = optimize_calls
    assert call["final"] is False
    assert call["conv_method"] == "FFTConv"
    assert call["tolerance"] == 0.006371  # km, as written in the config


@pytest.mark.parametrize(
    "search, multivariate", [("joint", True), ("independent", False)]
)
def test_sigma_search_selects_multivariate(
    optimize_calls, emission, with_pyfes, search, multivariate
):
    run = DemoRun(DemoConfig("complete", sigma_search=search))
    run.fit(emission, fit_root="two_sigma", resampling_info={})
    (call,) = optimize_calls
    assert call["multivariate"] is multivariate
    assert "single_behav" not in call  # the default of optimize_pdf: one per behaviour


def test_joint_search_settings_are_passed_on(optimize_calls, emission, with_pyfes):
    config = DemoConfig("complete", multivariate_maxfev=50)
    DemoRun(config).fit(emission, fit_root="two_sigma", resampling_info={})
    (call,) = optimize_calls
    assert call["multivariate_xtol"] == 1.0
    assert call["multivariate_ftol"] == 1e-4
    assert call["multivariate_maxfev"] == 50


@pytest.mark.parametrize(
    "name, value",
    [
        ("multivariate_xtol_km", 0),
        ("multivariate_ftol", -1),
        ("multivariate_maxfev", 0),
    ],
)
def test_joint_search_settings_are_checked(name, value):
    with pytest.raises(ValueError, match=name):
        DemoConfig("complete", **{name: value}).validate()


def test_slow_speed_fraction_scales_the_second_sigma(
    optimize_calls, emission, with_pyfes
):
    config = DemoConfig("complete", slow_speed_fraction=0.25)
    run = DemoRun(config)
    run.fit(emission, fit_root="two_sigma", resampling_info={})
    # the upper limit of the search is the speed times the time step
    expected = run.sigma_min_km_from_grid(
        emission, config.maximum_speed_km_per_day * 0.25
    )
    assert optimize_calls[0]["sigma_min"] == expected


def test_both_yaml_presets_load_and_validate(with_pyfes):
    for name, variant in (("base", "base"), ("complete", "complete")):
        settings = load_yaml(name)
        assert isinstance(settings, dict)
        config = DemoConfig(**settings)
        assert config.variant == variant
        config.validate()
        DemoRun(config)


@pytest.mark.parametrize("name", ["base", "complete"])
def test_every_yaml_key_is_a_demo_config_field(name):
    assert set(load_yaml(name)) <= {f.name for f in fields(DemoConfig)}


def test_complete_yaml_lists_every_setting_and_every_choice():
    text = (ROOT / "notebooks" / "complete.yaml").read_text()
    settings = load_yaml("complete")
    left_out = {"relative_depth_threshold"}  # meaningless settings
    assert {f.name for f in fields(DemoConfig)} - left_out == set(settings)
    for name, values in CHOICES.items():
        assert f"# Allowed values for {name}:" in text
        for value, meaning in values.items():
            assert f"#   {value}: {meaning}" in text
    # the values that are chosen are allowed ones
    for name in ("variant", "conv_method", "score", "sigma_split", "sigma_search"):
        assert settings[name] in CHOICES[name]
    for mode in settings["track_modes"]:
        assert mode in CHOICES["track_modes"]


def test_base_yaml_stays_simple():
    complete = load_yaml("complete")
    base = load_yaml("base")
    assert len(base) < len(complete) / 2
    assert "use_tide" not in base and "use_bathymetry" not in base


def run_demo_script():
    spec = importlib.util.spec_from_file_location(
        "run_demo", ROOT / "notebooks" / "run_demo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_list_choices_prints_every_choice_without_a_config(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["run_demo.py", "--list-choices"])
    run_demo_script().main()
    output = capsys.readouterr().out
    assert output.strip() == describe_choices()
    for name, values in CHOICES.items():
        assert f"{name}:" in output
        assert all(value in output for value in values)


def test_config_is_required_without_list_choices(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["run_demo.py"])
    with pytest.raises(SystemExit):
        run_demo_script().main()
    assert "--config" in capsys.readouterr().err


class FakeTrajectories:
    """The decoded tracks of a run: each track has an id and a table of points."""

    def __init__(self, points):
        self.trajectories = [
            SimpleNamespace(id=mode, df=list(range(n))) for mode, n in points.items()
        ]


def run_script_with_tracks(monkeypatch, tmp_path, points, min_track_points):
    path = tmp_path / "config.yaml"
    path.write_text(
        "variant: base\n"
        "track_modes: [mode, mean]\n"
        f"min_track_points: {min_track_points}\n"
    )

    class FakeRun:
        report_folder = None

        def __init__(self, config):
            self.config = config

        def run(self):
            return "run-root", FakeTrajectories(points)

    module = run_demo_script()
    monkeypatch.setattr(module, "DemoRun", FakeRun)
    monkeypatch.setattr("sys.argv", ["run_demo.py", "--config", str(path)])
    module.main()


@pytest.mark.parametrize("min_track_points", [2, 5])
def test_run_demo_script_checks_the_track_length_from_the_config(
    monkeypatch, tmp_path, capsys, min_track_points
):
    points = {"mode": 5, "mean": 5}
    run_script_with_tracks(monkeypatch, tmp_path, points, min_track_points)
    assert "Decoded A19124" in capsys.readouterr().out
    # one point fewer than the configured minimum fails: no length is fixed in the script
    with pytest.raises(RuntimeError, match=f"at least {min_track_points} points"):
        run_script_with_tracks(
            monkeypatch,
            tmp_path,
            {"mode": min_track_points - 1, "mean": 5},
            min_track_points,
        )


def test_run_demo_script_needs_every_track_mode(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="trajectories for"):
        run_script_with_tracks(monkeypatch, tmp_path, {"mode": 5}, 2)


def test_unknown_yaml_key_is_refused_by_the_script(monkeypatch, tmp_path, capsys):
    path = tmp_path / "bad.yaml"
    path.write_text("variant: base\nnot_a_setting: 1\n")
    monkeypatch.setattr("sys.argv", ["run_demo.py", "--config", str(path)])
    with pytest.raises(SystemExit):
        run_demo_script().main()
    assert "not_a_setting" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Settings reach the library as they are written (km stay km)


def test_lengths_reach_optimize_pdf_in_km_as_configured(optimize_calls, emission):
    config = DemoConfig("base", tolerance_km=0.5, sigma_min_km=0.3)
    DemoRun(config).fit(emission)
    (call,) = optimize_calls
    assert call["tolerance"] == 0.5
    assert call["sigma_min"] == 0.3


def test_emission_stds_reach_the_emission_in_km(monkeypatch):
    from pangeo_fish import helpers

    seen = {}

    def fake_emission(**kwargs):
        seen.update(kwargs)
        return "emission", None

    monkeypatch.setattr(helpers, "compute_emission_pdf", fake_emission)
    tag = {"tagging_events": SimpleNamespace(ds="events")}
    config = DemoConfig("base", initial_std_km=1.5, recapture_std_km=2.5)
    DemoRun(config).temperature(tag, "diff")
    assert (seen["initial_std"], seen["recapture_std"]) == (1.5, 2.5)


def test_old_unit_less_names_are_refused():
    for old in ("initial_std", "recapture_std", "tolerance", "time_chunk", "dims"):
        with pytest.raises(TypeError, match=old):
            DemoConfig("base", **{old: 1})


def test_land_barrier_reaches_optimize_pdf(optimize_calls, emission):
    DemoRun(DemoConfig("base")).fit(emission)
    barrier = DemoConfig("base", conv_method="HealpixAnalyseConv", land_barrier=True)
    DemoRun(barrier).fit(emission)
    assert [call["land_barrier"] for call in optimize_calls] == [False, True]
    assert optimize_calls[1]["conv_method"] == "HealpixAnalyseConv"


def test_land_barrier_changes_the_experiment_name():
    default = DemoRun(DemoConfig("base")).experiment
    config = DemoConfig("base", conv_method="HealpixAnalyseConv", land_barrier=True)
    assert "_landbarrier" in DemoRun(config).experiment != default


@pytest.mark.parametrize(
    "method", ["FFTConv", "LargeHealpixConv", "HealpixAnalyseLargeConv"]
)
def test_land_barrier_is_refused_without_the_barrier_convolution(method):
    config = DemoConfig("base", land_barrier=True, conv_method=method)
    with pytest.raises(ValueError, match="needs conv_method: HealpixAnalyseConv"):
        config.validate()


def test_land_barrier_is_refused_with_the_default_convolution():
    # the default is FFTConv, which has no barrier: the user must choose the method
    assert DemoConfig("base").conv_method == "FFTConv"
    with pytest.raises(ValueError, match="needs conv_method: HealpixAnalyseConv"):
        DemoConfig("base", land_barrier=True).validate()


def test_land_barrier_is_accepted_with_healpix_analyse_conv():
    DemoConfig("base", land_barrier=True, conv_method="HealpixAnalyseConv").validate()


def test_sphere_warns_and_wgs84_does_not():
    with pytest.warns(UserWarning, match="WGS84 is the default"):
        DemoConfig("base", ellipsoid="sphere").validate()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DemoConfig("base").validate()


def test_sigma_min_default_is_half_a_cell_with_the_library_floor():
    from pangeo_fish.sigma import DEFAULT_SIGMA_MIN_KM
    from pangeo_fish.utils import cell_size_km

    level10 = DemoRun(DemoConfig("base", refinement_level=10))
    assert level10.grid_sigma_min_km == pytest.approx(cell_size_km(10) / 2)
    # a cell finer than the floor: the floor of the library applies
    level16 = DemoRun(DemoConfig("base", refinement_level=16))
    assert cell_size_km(16) / 2 < DEFAULT_SIGMA_MIN_KM
    assert level16.grid_sigma_min_km == DEFAULT_SIGMA_MIN_KM


def test_sigma_min_km_replaces_the_derived_bound(optimize_calls, emission):
    # 0.1 km is below the floor of the library and half a cell: it is used as written
    run = DemoRun(DemoConfig("base", sigma_min_km=0.1))
    assert run.sigma_min_km_from_grid(emission, 60) == 0.1
    run.fit(emission)
    assert optimize_calls[0]["sigma_min"] == 0.1
    # and the derived bound is lower than that of a coarser grid only through the cell
    default = DemoRun(DemoConfig("base"))
    assert default.sigma_min_km_from_grid(emission, 60) > 0.1


def test_sigma_min_km_must_be_positive():
    with pytest.raises(ValueError, match="sigma_min_km"):
        DemoConfig("base", sigma_min_km=0).validate()


def test_chunk_time_is_the_one_chunk_setting(monkeypatch):
    from pangeo_fish import runstore, storage

    monkeypatch.setattr(storage, "DEFAULT_TIME_CHUNK", 1)
    monkeypatch.setattr(runstore, "prepare_run", lambda root, **kwargs: root)
    config = DemoConfig("base", chunk_time=7)
    run = DemoRun(config)
    run.prepare()
    assert storage.DEFAULT_TIME_CHUNK == 7
    assert run.chunks == {"time": 7, "cells": -1}
    with pytest.raises(ValueError, match="chunk_time"):
        DemoConfig("base", chunk_time=-1).validate()


def test_in_memory_defaults_are_those_of_the_library():
    import inspect

    from pangeo_fish import helpers

    config = DemoConfig("base")
    assert config.in_memory is True
    assert config.chunk_memory_limit == helpers.DEFAULT_CHUNK_MEMORY_LIMIT
    for function in (helpers.optimize_pdf, helpers.compute_states):
        parameters = inspect.signature(function).parameters
        assert parameters["in_memory"].default is config.in_memory
        assert parameters["chunk_memory_limit"].default == config.chunk_memory_limit


@pytest.mark.parametrize(
    "settings",
    [{}, {"in_memory": False}, {"in_memory": False, "chunk_memory_limit": "500MiB"}],
)
def test_in_memory_settings_reach_the_sigma_search_and_the_states(
    optimize_calls, emission, monkeypatch, settings
):
    from pangeo_fish import helpers

    states_calls = []
    monkeypatch.setattr(
        helpers, "compute_states", lambda **kwargs: states_calls.append(kwargs)
    )
    config = DemoConfig("base", **settings)
    config.validate()
    run = DemoRun(config)
    run.fit(emission)
    run.states()
    expected = {"in_memory": True, "chunk_memory_limit": "2GiB"} | settings
    for call in (*optimize_calls, *states_calls):
        assert {name: call[name] for name in expected} == expected
    assert len(optimize_calls) == len(states_calls) == 1


@pytest.mark.parametrize("value", ["2GiB", "500MiB", 2**30])
def test_chunk_memory_limit_accepts_bytes_and_sizes(value):
    DemoConfig("base", in_memory=False, chunk_memory_limit=value).validate()


@pytest.mark.parametrize("value", [0, -1, "0GiB", "plenty", 1.5, True, None])
def test_chunk_memory_limit_must_be_a_positive_size(value):
    with pytest.raises(ValueError, match="chunk_memory_limit"):
        DemoConfig("base", chunk_memory_limit=value).validate()


@pytest.mark.parametrize("value", ["false", 0, None])
def test_in_memory_must_be_a_boolean(value):
    with pytest.raises(ValueError, match="in_memory"):
        DemoConfig("base", in_memory=value).validate()


def test_grid_dimension_is_not_a_setting():
    assert "dims" not in {f.name for f in fields(DemoConfig)}
    assert DemoRun(DemoConfig("base")).dims == ["cells"]


# ---------------------------------------------------------------------------
# The two-sigma bounds and the tide inputs


def test_prepare_two_sigma_bounds_follow_the_speed_and_the_fraction(
    monkeypatch, with_pyfes
):
    from pangeo_fish import helpers, runstore

    time = pd.date_range("2022-06-01", periods=4, freq="D")
    emission = xr.Dataset(
        {"pdf": (("time", "cells"), np.ones((4, 2)))}, coords={"time": time}
    )
    flags = xr.DataArray([0, 1, 0, 1], dims="time", coords={"time": time})
    stamped = {}

    def fake_stamp(*, pdf, mask, sigma_bounds_dict):
        stamped.update(mask=mask, bounds=sigma_bounds_dict)
        return pdf

    monkeypatch.setattr(helpers, "stamp_parameter_indices_from_mask", fake_stamp)
    monkeypatch.setattr(runstore, "prepare_run", lambda root, **kwargs: "fit-root")
    monkeypatch.setattr(
        runstore, "open_source", lambda *a, **k: xr.Dataset({"behav_found": flags})
    )
    run = DemoRun(
        DemoConfig("complete", maximum_speed_km_per_day=40, slow_speed_fraction=0.25)
    )
    monkeypatch.setattr(run, "open_step", lambda name: emission)
    fit_root, _, mask = run.prepare_two_sigma()
    assert fit_root == "fit-root"
    assert list(stamped["mask"]) == [0, 1, 0, 1] and mask.dtype == np.int8
    assert stamped["bounds"][0] == (0, run.maximum_speed)
    lower, upper = stamped["bounds"][1]
    assert lower == 0
    assert upper.to("km / day").magnitude == pytest.approx(10)  # 40 * 0.25


def test_prepare_two_sigma_needs_the_tide_behaviour_split():
    with pytest.raises(ValueError, match="tide_behaviour"):
        DemoRun(DemoConfig("base")).prepare_two_sigma()


def run_tide_stage(monkeypatch, tag_test, method="healpix"):
    """Run ``DemoRun.tide`` with the likelihood and the writer replaced by recorders."""
    from pangeo_fish import tide_healpix

    seen = {}

    def fake_likelihood(*args, **kwargs):
        seen["likelihood"] = kwargs
        return "likelihood"

    def fake_write(likelihood, root, behav_found, storage_options=None):
        seen["behav"] = behav_found

    monkeypatch.setattr(tide_healpix, "still_tag_tide_likelihood", fake_likelihood)
    monkeypatch.setattr(tide_healpix, "write_tide_pdf_healpix", fake_write)
    run = DemoRun(DemoConfig("complete", tide_method=method))
    monkeypatch.setattr(run, "tide_constants", lambda path, cell_ids: "constants")
    run.tide(tag_test, None, None, None)
    return seen


def tag_with_flags(times, flags):
    times = pd.DatetimeIndex(times)
    return xr.Dataset(
        {
            "depth": ("time", np.linspace(5, 9, times.size)),
            "tide_found": ("time", np.ones(times.size)),
            "behav_found": ("time", np.asarray(flags, dtype=float)),
        },
        coords={"time": times},
    )


def test_tide_flags_go_to_the_step_that_contains_them(monkeypatch, with_pyfes):
    # a flag belongs to [T, T + 1 day) and is labelled by T, as the HMM steps are:
    # 23:00 of day D is in D, 00:30 of day D + 1 is in D + 1
    tag_test = tag_with_flags(
        [
            "2022-06-01 00:00",
            "2022-06-01 23:00",
            "2022-06-02 00:30",
            "2022-06-02 11:00",
        ],
        [1, 0, 0, 0],
    )
    seen = run_tide_stage(monkeypatch, tag_test)
    assert seen["likelihood"]["time_step"] == demo_module.TIDE_TIME_STEP == "1D"
    flags = seen["behav"].to_series()
    assert list(flags.index) == [
        pd.Timestamp("2022-06-01"),
        pd.Timestamp("2022-06-02"),
    ]
    assert list(flags) == [1, 0]  # the 1 at 00:00 of June 1 stays on June 1
    late = tag_with_flags(
        ["2022-06-01 05:00", "2022-06-01 23:00", "2022-06-02 00:30"], [0, 0, 1]
    )
    flags = run_tide_stage(monkeypatch, late)["behav"].to_series()
    assert list(flags) == [0, 1]  # 00:30 is in the next step, not in June 1


def test_tide_flag_values_follow_the_day_not_a_centred_window(monkeypatch, with_pyfes):
    # 18:00 of June 1 is in [June 1, June 2). A centred window (T - 12 h, T + 12 h]
    # labelled T = June 2 would take it (and 06:00 of June 2 would go to June 2 too).
    tag_test = tag_with_flags(
        ["2022-06-01 06:00", "2022-06-01 18:00", "2022-06-02 06:00"], [0, 1, 0]
    )
    flags = run_tide_stage(monkeypatch, tag_test)["behav"].to_series()
    assert flags[pd.Timestamp("2022-06-01")] == 1
    assert flags[pd.Timestamp("2022-06-02")] == 0


def test_tide_flags_around_noon_all_belong_to_the_same_day(monkeypatch, with_pyfes):
    # 12:00 is the edge of the centred windows of earlier versions: here it is
    # inside the day, like the samples just before and after it
    tag_test = tag_with_flags(
        [
            "2022-06-01 11:59",
            "2022-06-01 12:00",
            "2022-06-01 12:01",
            "2022-06-02 11:59",
            "2022-06-02 12:00",
            "2022-06-02 12:01",
        ],
        [1, 0, 0, 0, 0, 1],
    )
    flags = run_tide_stage(monkeypatch, tag_test)["behav"].to_series()
    assert list(flags.index) == [pd.Timestamp("2022-06-01"), pd.Timestamp("2022-06-02")]
    assert list(flags) == [1, 1]
    for day, kept in (("2022-06-01", [0, 1]), ("2022-06-02", [1, 0])):
        only = tag_with_flags(
            [f"{day} 11:59", f"{day} 12:00", f"{day} 12:01"], [1, 0, 0]
        )
        assert list(run_tide_stage(monkeypatch, only)["behav"]) == [1]
        only = tag_with_flags(
            [f"{day} 11:59", f"{day} 12:00", f"{day} 12:01"], [0, 0, 1]
        )
        assert list(run_tide_stage(monkeypatch, only)["behav"]) == [1]


def test_tide_flag_times_are_the_labels_of_the_likelihood(monkeypatch, with_pyfes):
    from pangeo_fish.tide_healpix import _output_steps

    hours = pd.date_range("2022-06-01 03:00", periods=24 * 4, freq="h")
    # flags at 18:00 of June 1 and at 13:00 of June 3 (both after noon)
    marked = pd.to_datetime(["2022-06-01 18:00", "2022-06-03 13:00"])
    tag_test = tag_with_flags(hours, hours.isin(marked))
    flags = run_tide_stage(monkeypatch, tag_test)["behav"]
    # the output steps of the likelihood (start labels) for the same record
    _, labels, _, _ = _output_steps(
        None, demo_module.TIDE_TIME_STEP, hours[0], hours[-1]
    )
    assert pd.DatetimeIndex(flags.time.values).equals(labels)
    # and the values are the daily maxima of the flags of the same days
    expected = tag_test.behav_found.to_series().groupby(hours.floor("D")).max()
    assert list(flags.values) == list(expected.values)
    assert list(expected.values) == [1, 0, 1, 0, 0]


def run_harmonic_tide_stage(monkeypatch, tag_test, **settings):
    """``DemoRun.tide`` with ``tide_method="harmonic"`` and recording replacements."""
    from pangeo_fish import tide_healpix

    seen = {}

    def fake_harmonic(depth, constants, **kwargs):
        seen["depth"] = depth
        seen["harmonic"] = kwargs
        return "likelihood"

    def refuse(*args, **kwargs):
        raise AssertionError("only the harmonic likelihood may be computed")

    def fake_write(likelihood, root, behav_found, storage_options=None):
        seen["written"] = likelihood
        seen["behav"] = behav_found

    monkeypatch.setattr(tide_healpix, "harmonic_tide_likelihood", fake_harmonic)
    monkeypatch.setattr(tide_healpix, "still_tag_tide_likelihood", refuse)
    monkeypatch.setattr(tide_healpix, "pedersen_tide_likelihood", refuse)
    monkeypatch.setattr(tide_healpix, "write_tide_pdf_healpix", fake_write)
    run = DemoRun(DemoConfig("complete", tide_method="harmonic", **settings))
    monkeypatch.setattr(run, "tide_constants", lambda path, cell_ids: "constants")
    run.tide(tag_test, None, None, None)
    return seen


def four_hours_without_flags():
    return tag_with_flags(pd.date_range("2022-06-01", periods=4, freq="h"), [0] * 4)


def test_harmonic_is_a_demo_tide_method(with_pyfes):
    assert "harmonic" in CHOICES["tide_method"]
    config = DemoConfig("complete", tide_method="harmonic")
    config.validate()


def test_harmonic_tide_uses_every_depth_sample_on_the_daily_steps(
    monkeypatch, with_pyfes
):
    # the samples not flagged by detect_tide (tide_found 0) are used too: the
    # harmonic method is for a fish that swims
    times = pd.date_range("2022-06-01", periods=6, freq="6h")
    tag_test = tag_with_flags(times, [0, 1, 0, 0, 0, 0])
    tag_test["tide_found"] = ("time", np.zeros(times.size))
    seen = run_harmonic_tide_stage(monkeypatch, tag_test)
    assert seen["harmonic"] == {"time_step": demo_module.TIDE_TIME_STEP}
    assert seen["depth"].index.equals(times)
    assert seen["written"] == "likelihood"
    assert list(seen["behav"].values) == [1, 0]


def test_harmonic_settings_are_passed_on(monkeypatch, with_pyfes):
    tag_test = four_hours_without_flags()
    seen = run_harmonic_tide_stage(
        monkeypatch,
        tag_test,
        tide_harmonic_kwargs={"window": "7D", "max_gain": 1.5},
    )
    assert seen["harmonic"] == {
        "time_step": demo_module.TIDE_TIME_STEP,
        "window": "7D",
        "max_gain": 1.5,
    }


@pytest.mark.parametrize("key", ["time_step", "steps"])
def test_harmonic_settings_cannot_change_the_steps(monkeypatch, with_pyfes, key):
    tag_test = four_hours_without_flags()
    with pytest.raises(ValueError, match="fixed steps"):
        run_harmonic_tide_stage(monkeypatch, tag_test, tide_harmonic_kwargs={key: "1h"})


def test_harmonic_settings_warn_with_another_method(with_pyfes):
    config = DemoConfig(
        "complete", tide_method="healpix", tide_harmonic_kwargs={"window": "7D"}
    )
    with pytest.warns(UserWarning, match="tide_harmonic_kwargs is ignored"):
        config.validate()


def test_harmonic_settings_must_be_a_dict(with_pyfes):
    config = DemoConfig("complete", tide_method="harmonic", tide_harmonic_kwargs="7D")
    with pytest.raises(ValueError, match="must be a dict"):
        config.validate()


def test_bad_harmonic_settings_fail_before_any_computation(with_pyfes):
    # refused by validate(), i.e. when the run is made, not in the tide stage
    config = DemoConfig(
        "complete", tide_method="harmonic", tide_harmonic_kwargs={"steps": None}
    )
    with pytest.raises(ValueError, match="fixed steps"):
        DemoRun(config)


def test_tpxo9_file_comes_from_the_setting(monkeypatch):
    import fsspec

    opened = []
    monkeypatch.setattr(fsspec, "open_local", lambda path: opened.append(path) or path)
    default = DemoConfig("base")
    DemoRun(default).open_tide_file()
    assert opened[-1] == f"simplecache::{default.tpxo9_url}"
    DemoRun(DemoConfig("base", tpxo9_url="/data/tpxo.nc")).open_tide_file()
    assert opened[-1] == "/data/tpxo.nc"
    # an explicit source still wins
    other = DemoConfig("base", tide_model_source="/data/mine.nc")
    DemoRun(other).open_tide_file()
    assert opened[-1] == "/data/mine.nc"


@pytest.mark.parametrize("margin", [0, 0.1, 0.5])
def test_bathymetry_is_cut_with_the_configured_margin(margin):
    latitude = np.round(np.arange(45, 53, 0.05), 2)
    longitude = np.round(np.arange(-8, 1, 0.05), 2)
    bathy = xr.Dataset(
        {
            "elevation": (
                ("latitude", "longitude"),
                np.zeros((latitude.size, longitude.size)),
            )
        },
        coords={"latitude": latitude, "longitude": longitude},
    )
    config = DemoConfig(
        "base",
        bbox={"latitude": [46, 51.5], "longitude": [-7, 0]},
        bathy_margin_deg=margin,
    )
    subset = DemoRun(config).subset_bathymetry(bathy)
    assert subset.latitude.min() == pytest.approx(46 - margin, abs=0.05)
    assert subset.latitude.max() == pytest.approx(51.5 + margin, abs=0.05)
    assert subset.longitude.min() == pytest.approx(-7 - margin, abs=0.05)
    assert subset.longitude.max() == pytest.approx(0 + margin, abs=0.05)


def test_bathymetry_margin_must_not_be_negative():
    with pytest.raises(ValueError, match="bathy_margin_deg"):
        DemoConfig("base", bathy_margin_deg=-0.1).validate()
    DemoConfig("base", bathy_margin_deg=0).validate()


def test_presets_and_readme_state_the_demo_convolution():
    # the demos choose HealpixAnalyseConv (small domain, land barrier possible); the
    # default of DemoConfig stays FFTConv
    assert DemoConfig("base").conv_method == "FFTConv"
    assert load_yaml("complete")["conv_method"] == "HealpixAnalyseConv"
    assert load_yaml("base")["conv_method"] == "HealpixAnalyseConv"
    readme = (ROOT / "notebooks" / "README.md").read_text()
    (row,) = [
        line for line in readme.splitlines() if "Convolution (`conv_method`)" in line
    ]
    assert "`HealpixAnalyseConv`" in row
    assert "`conv_method` is `HealpixAnalyseConv` in both demos" in readme


def test_report_is_off_in_the_library_and_on_in_the_demo_files():
    assert DemoConfig("base").report is False
    assert load_yaml("base")["report"] is True
    assert load_yaml("complete")["report"] is True
    assert load_yaml("complete")["report_video"] is True


def test_video_time_step_must_be_positive():
    with pytest.raises(ValueError, match="video_time_step"):
        DemoConfig("base", video_time_step=0).validate()
    DemoConfig("base", video_time_step=3).validate()


def test_run_demo_report_option_overrides_the_yaml(tmp_path, monkeypatch):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "run_demo", ROOT / "notebooks" / "run_demo.py"
    )
    run_demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_demo)
    seen = {}

    class Stop(Exception):
        pass

    class FakeRun:
        def __init__(self, config):
            seen["report"] = config.report
            raise Stop

    monkeypatch.setattr(run_demo, "DemoRun", FakeRun)
    for flag, expected in (("--report", True), ("--no-report", False)):
        monkeypatch.setattr(
            sys,
            "argv",
            ["run_demo.py", "--config", str(ROOT / "notebooks" / "base.yaml"), flag],
        )
        with pytest.raises(Stop):
            run_demo.main()
        assert seen["report"] is expected


def test_papermill_check_cell_follows_the_base_demo(monkeypatch, tmp_path):
    """ci/check_papermill.py: the injected check cell holds for the current notebook.

    Runs the parameters, DemoRun and prepare cells of the base demo with the
    overrides of the check, then the text of the check cell, in this process.
    """
    notebook_cells = load_demo("base")["cells"]
    start = next(
        i
        for i, cell in enumerate(notebook_cells)
        if "parameters" in cell["metadata"].get("tags", [])
    )
    source = ["".join(cell["source"]) for cell in notebook_cells[start : start + 3]]
    namespace = {"__name__": "check_cell"}
    monkeypatch.chdir(tmp_path)
    # the overrides of ci/check_papermill.py, applied after the defaults as Papermill does
    overrides = (
        'tag_name = "A18828"\n'
        'scratch_root = "./overridden-results"\n'
        "receiver_buffer_m = 1500\n"
        "maximum_speed_km_per_day = 33\n"
    )
    exec(source[0] + "\n" + overrides, namespace)
    exec(source[1], namespace)
    exec(source[2], namespace)
    expected = (
        "./overridden-results/pangeo-fish-demo.zarr/A18828/"
        f"level{namespace['refinement_level']}__temp_acoustic_"
        f"{namespace['conv_method']}"
    )
    assert namespace["target_root"] == expected
    exec(CHECK_CELL, namespace)


def test_run_writes_the_tag_record(tmp_path, monkeypatch):
    """The run store gets tag_time, tag_temperature and tag_depth (issue 469)."""
    from pangeo_fish import runstore

    time = pd.date_range("2024-01-01", periods=20, freq="1h")
    dst = xr.Dataset(
        {
            "temperature": ("time", np.linspace(10.0, 12.0, 20)),
            "pressure": ("time", np.linspace(1.0, 5.0, 20)),
        },
        coords={"time": time},
    )
    tag = {"dst": dst.to_array().to_dataset("variable")}
    tag = {"dst": SimpleNamespace(to_dataset=lambda: dst)}

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    run = DemoRun(
        DemoConfig(
            "base",
            scratch_root=str(tmp_path),
            project_name="p",
            tag_name="T1",
            experiment="e1",
        )
    )
    monkeypatch.setattr(run, "authenticate", lambda: None)
    monkeypatch.setattr(run, "load_tag", lambda: (tag, dst, slice(None)))
    monkeypatch.setattr(run, "load_model", stop)
    with pytest.raises(Stop):
        run.run()
    stored = runstore.open_run(run.target_root)
    np.testing.assert_allclose(stored["tag_temperature"], dst["temperature"], rtol=1e-6)
    np.testing.assert_allclose(stored["tag_depth"], dst["pressure"], rtol=1e-6)
    assert stored["tag_time"].size == 20
    # a run resumed after the record keeps it instead of failing
    with pytest.raises(Stop):
        run.run()
