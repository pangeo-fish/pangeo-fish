"""Execute one of the two user-facing demos, retaining partial failure evidence."""

import base64
import configparser
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import nbformat
import papermill as pm
import yaml
from demo_configuration import demo_settings, tag_source_parameters
from papermill.iorw import LocalHandler, papermill_io


def _run_groups(work):
    """Folders of the Zarr groups that hold ``states`` (runs of the run-store layout)."""
    import json as _json

    for meta in sorted(work.rglob("zarr.json")):
        try:
            node = _json.loads(meta.read_text())
        except ValueError:
            continue
        if node.get("node_type") == "group" and (meta.parent / "states").is_dir():
            yield meta.parent


# State 0 of the filter is the initial pdf as given (a normal around the release
# position, not multiplied by the emission and not masked); only the states after a
# prediction step are masked. At fine levels its tail can reach coastal land cells,
# so the first time step only has to carry little land mass.
MAX_INITIAL_LAND_MASS = 1e-3


def check_land(probabilities, mask):
    """Check the probability on land cells and return the land mass at time 0.

    Every time step after the first must be zero on land (``atol=1e-12``). The
    first one is the initial pdf as given, so its land mass only has to be small.
    """
    import numpy as np

    land = probabilities.where(~mask.astype(bool)).fillna(0)
    initial = float(land.isel(time=0).sum().compute())
    assert initial < MAX_INITIAL_LAND_MASS, (
        f"land mass {initial:.3g} at the first time step (state 0, the initial pdf "
        f"as given) is not below {MAX_INITIAL_LAND_MASS:g}"
    )
    np.testing.assert_allclose(
        land.isel(time=slice(1, None)).compute(),
        0,
        atol=1e-12,
        err_msg="probability on land after the first time step",
    )
    return initial


def check_saved_states(work):
    import numpy as np
    import xarray as xr
    import zarr

    results = []
    for path in _run_groups(work):
        with xr.open_zarr(path, consolidated=True) as run:
            probabilities = run["states"]
            spatial = [dim for dim in probabilities.dims if dim != "time"]
            totals = probabilities.sum(spatial).compute().values
            np.testing.assert_allclose(totals, 1, atol=1e-6, rtol=1e-6)
            assert not bool(
                (probabilities < -1e-12).any().compute()
            ), "negative probability"
            assert "pdf_combined" in run, "states without the combined emission"
            initial_land_mass = None
            if "mask" in run:
                initial_land_mass = check_land(probabilities, run["mask"])
            assert zarr.open_group(path).metadata.zarr_format == 3
            attrs = zarr.open_group(path).attrs
            assert "dggs" in attrs and "parameters" in attrs
            results.append(
                {
                    "store": str(path.relative_to(work)),
                    "timesteps": len(totals),
                    "initial_land_mass": initial_land_mass,
                }
            )
    if not results:
        raise AssertionError("No saved state probabilities were produced")
    return results


def run_configured_demo(name, parameters, output, redact):
    """Use the CLI entry point with the same tag and source overrides as Papermill."""
    preset = Path(f"notebooks/{name}.yaml")
    config = yaml.safe_load(preset.read_text(encoding="utf-8")) | parameters
    config_path = output / "script-config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    summary_path = output / "script-summary.json"
    result = subprocess.run(
        [
            sys.executable,
            "notebooks/run_demo.py",
            "--config",
            str(config_path),
            "--output-root",
            str(output / "script-work"),
            "--summary",
            str(summary_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    (output / "script.log").write_text(redact(result.stdout), encoding="utf-8")
    if result.returncode:
        print(redact(result.stdout)[-5000:], flush=True)
        raise RuntimeError(f"The {name} YAML demo exited with code {result.returncode}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def main(name, *, verify_script=False):
    if name not in {"base", "complete"}:
        raise ValueError("Only base and complete demos are supported")
    source = Path(f"notebooks/pangeo-fish-{name}-demo.ipynb")
    output = (Path("demo-results") / name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(source, as_version=4)
    source_code_cells = sum(c.cell_type == "code" for c in notebook.cells)
    settings, parameters = demo_settings(
        notebook, os.environ.get("DEMO_TAG_NAME", "A19124")
    )
    # An empty DEMO_TAG_SOURCE means the default of ci/demo_configuration.py.
    tag_source = tag_source_parameters(os.environ.get("DEMO_TAG_SOURCE"))
    settings, parameters = settings | tag_source, parameters | tag_source
    if name == "complete":
        sources = {
            key: value
            for key, env in (
                ("bathy_url", "DEMO_BATHY_URL"),
                ("tide_model_source", "DEMO_TIDE_MODEL_SOURCE"),
            )
            if (value := os.environ.get(env))
        }
        settings, parameters = settings | sources, parameters | sources
    if settings["tag_name"] == "A18828" and name != "base":
        raise ValueError("A18828 trials are restricted to base-demo")
    # Stored outputs are not evidence of this run.
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    work = output / "work"
    work.mkdir(exist_ok=True)
    credentials = os.environ.get("COPERNICUS_CREDENTIALS_FILE_CONTENT", "")
    sensitive = []
    if credentials:
        config = configparser.RawConfigParser()
        config.read_string(base64.standard_b64decode(credentials).decode("utf8"))
        sensitive = list(dict(config.items("credentials")).values())

    def redact(text):
        for value in sensitive:
            text = text.replace(value, "[REDACTED]")
        return text

    class RedactedOutput(LocalHandler):
        def write(self, buf, path):
            super().write(redact(buf), path.removeprefix("redacted://"))

        def pretty_path(self, path):
            return path.removeprefix("redacted://")

    papermill_io.register("redacted://", RedactedOutput())

    def save_notebook():
        (output / "executed.ipynb").write_text(redact(nbformat.writes(notebook)))

    if credentials:
        credential_root = Path(
            os.environ.get("COPERNICUSMARINE_CREDENTIALS_DIRECTORY") or Path.home()
        )
        folder = credential_root / ".copernicusmarine"
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / ".copernicusmarine-credentials"
        # Create with restricted permissions and leave any existing login alone.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write(credentials)
    summary = {
        "notebook": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "settings": settings,
        "engine": "papermill",
        "parameters": parameters,
        "source_code_cells": source_code_cells,
        "code_cells": sum(c.cell_type == "code" for c in notebook.cells),
        "completed_cells": [],
        "status": "running",
    }
    cell_started = {}
    summary["cell_seconds"] = {}

    def checkpoint():
        summary["elapsed_seconds"] = time.monotonic() - start
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def started(cell, cell_index, **kwargs):
        if cell.cell_type != "code":
            return
        print(f"Starting cell {cell_index}", flush=True)
        summary["active_cell"] = cell_index
        cell_started[cell_index] = time.monotonic()
        checkpoint()

    def completed(cell, cell_index, **kwargs):
        reply = kwargs.get("execute_reply", {})
        if reply.get("content", {}).get("status") == "ok":
            summary["completed_cells"].append(cell_index)
        summary["cell_seconds"][str(cell_index)] = (
            time.monotonic() - cell_started[cell_index]
        )
        print(f"Completed cell {cell_index}", flush=True)
        checkpoint()

    start = time.monotonic()
    try:
        notebook = pm.execute_notebook(
            notebook,
            "redacted://" + str(output / "executed.ipynb"),
            parameters=parameters,
            kernel_name="python3",
            language="python",
            cwd=str(work),
            execution_timeout=3600,
            progress_bar=False,
            on_cell_start=started,
            on_cell_executed=completed,
        )
        summary["code_cells"] = sum(c.cell_type == "code" for c in notebook.cells)
        summary["saved_states_checks"] = check_saved_states(work)
        if verify_script:
            summary["script_verification"] = run_configured_demo(
                name, parameters, output, redact
            )
        summary["status"] = "passed"
    except Exception as error:
        summary["status"] = "failed"
        summary["error"] = redact(str(error))
        raise
    finally:
        if (output / "executed.ipynb").is_file():
            notebook = nbformat.read(output / "executed.ipynb", as_version=4)
        summary["code_cells"] = sum(c.cell_type == "code" for c in notebook.cells)
        summary["elapsed_seconds"] = time.monotonic() - start
        save_notebook()
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if credentials:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1], verify_script=True)
