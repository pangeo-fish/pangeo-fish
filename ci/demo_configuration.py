"""Read serializable Papermill defaults without importing the scientific stack."""

import ast


def demo_settings(notebook, tag_name="A19124"):
    if tag_name not in {"A19124", "A18828"}:
        raise ValueError("Unsupported public demo tag")
    cells = [
        c
        for c in notebook["cells"]
        if "parameters" in c.get("metadata", {}).get("tags", [])
    ]
    if len(cells) != 1:
        raise ValueError("Expected exactly one Papermill parameters cell")
    values = {}
    for node in ast.parse("".join(cells[0]["source"])).body:
        if (
            not isinstance(node, ast.Assign)
            or len(node.targets) != 1
            or not isinstance(node.targets[0], ast.Name)
        ):
            raise ValueError("Papermill defaults must be simple literal assignments")
        values[node.targets[0].id] = ast.literal_eval(node.value)
    parameters = {"tag_name": tag_name}
    return values | parameters, parameters


# Where the demo tag files are read from. "eosc-minio" is the public read-only
# mirror of the data-taos demo tags on the Pangeo@EOSC MinIO. It is the default
# because data-taos.ifremer.fr is often unreachable. Only the tag files are
# mirrored. A repo can override Complete inputs with DEMO_BATHY_URL and
# DEMO_TIDE_MODEL_SOURCE.
#
# To switch the default back, swap the two lines below. The manual run
# (workflow_dispatch) has its own default in
# .github/workflows/demo-notebooks.yaml.
DEFAULT_TAG_SOURCE = "eosc-minio"
# DEFAULT_TAG_SOURCE = "data-taos"

TAG_SOURCES = {
    "data-taos": {},
    "eosc-minio": {
        "tag_root": "s3://todaka-pangeo-fish-demo/tag",
        "tag_storage_options": {
            "anon": True,
            "client_kwargs": {
                "endpoint_url": "https://pangeo-eosc-minioapi.vm.fedcloud.eu"
            },
        },
    },
}


def tag_source_parameters(source=None):
    source = source or DEFAULT_TAG_SOURCE
    if source not in TAG_SOURCES:
        raise ValueError(f"Unknown tag source {source!r}")
    return dict(TAG_SOURCES[source])


# Source of the check cell that ci/check_papermill.py injects after the parameters,
# DemoRun and prepare cells of the base demo. It is here, without heavy imports, so
# that a test can run it without a kernel.
# The expected target_root is built with the library's own naming functions from the
# effective parameters, so it follows the notebook (refinement level, convolution
# method) and still shows that the overridden tag and results root arrived.
CHECK_CELL = (
    'assert tag_name == "A18828"\n'
    "from pangeo_fish import runstore\n"
    "expected_root = runstore.run_path(\n"
    '    "./overridden-results/pangeo-fish-demo.zarr",\n'
    '    "A18828",\n'
    '    runstore.experiment_id(f"level{refinement_level}", f"temp_acoustic_{conv_method}"),\n'
    ")\n"
    "assert target_root == expected_root, (target_root, expected_root)\n"
    'assert demo.receiver_buffer.to("m").magnitude == 1500\n'
    'assert demo.maximum_speed.to("km/day").magnitude == 33\n'
    "import math\n"
    "import pandas as pd\n"
    "import pint_xarray\n"
    "import xarray as xr\n"
    'hourly = xr.Dataset(coords={"time": pd.date_range("2020-01-01", periods=4, freq="h")})\n'
    'daily = xr.Dataset(coords={"time": pd.date_range("2020-01-01", periods=4, freq="D")})\n'
    "assert math.isclose(demo.sigma_min_km_from_grid(hourly, 33), 33 / 48)\n"
    "assert demo.sigma_min_km_from_grid(daily, 33) == demo.grid_sigma_min_km\n"
    'print("papermill-test-password")'
)
