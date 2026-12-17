# Current demos

- [Base demo](pangeo-fish-base-demo.ipynb): temperature and acoustic evidence,
  movement fitting, state probabilities, trajectories and visualization.
- [Complete demo](pangeo-fish-complete-demo.ipynb): adds bathymetry, tide evidence
  and multiple movement parameters.

Both demos use public tag A19124 by default. Copernicus Marine credentials are
required for reference ocean-model data. Run each notebook from top to bottom.
The defaults shared by the demos are identical except for their output folders:

| Setting                                 | Both demos                                                 |
| --------------------------------------- | ---------------------------------------------------------- |
| BBOX                                    | Latitude 47.8–49.2, longitude −6.2–−3.8 (Ouessant, Molène) |
| HEALPix refinement level                | 11 (approximately 3.2 km)                                  |
| Optimization tolerance (`tolerance_km`) | `0.006371` km                                              |
| Convolution (`conv_method`)             | `HealpixAnalyseConv`                                       |
| Land barrier (`land_barrier`)           | `false`                                                    |
| Main trajectories                       | Viterbi, mode, mean                                        |
| Manual-sigma comparison trajectories    | mode, mean                                                 |

Three defaults are decided and not to be changed silently:

- `conv_method` is `HealpixAnalyseConv` in both demos: the exact WGS84 operator of
  healpix-analyse (sigma in metres), the only one that can keep the movement kernel
  out of land (`land_barrier`), and affordable on this small domain at level 11. The
  default of `DemoConfig`, `optimize_pdf` and the
  [convolution guide](../docs/choosing-conv-method.md) stays `FFTConv`: fast and
  smooth in sigma, it calls `HealPixFFTConv` of healpix-analyse; only the conversion
  of sigma from km to radians is the legacy one (`pangeo_fish.hmm.legacy_radians`,
  authalic radius), an approximation on WGS84. It needs a domain of radius up to 10
  degrees and has no land barrier. Use it, or `HealpixAnalyseLargeConv` (no domain
  limit, large sigma only), for a study area larger than the demo's.
- The lower bound of the sigma search is half a cell (1.6 km at level 11, never below
  0.6371 km): the search does not try movements that the grid cannot resolve. Set
  `sigma_min_km` (km) to replace this rule.
- `ellipsoid` is `WGS84`. `sphere` is accepted for regression tests only and gives a
  `UserWarning` (WGS84 is the default and the one to use for studies); studies with a
  wide domain, for example one crossing the antimeridian, are always WGS84.

For islands, headlands and narrow channels set `land_barrier: true` (the barrier
needs `conv_method: HealpixAnalyseConv`, see the
[convolution guide](../docs/choosing-conv-method.md)).

A run whose `conv_method` is not the `DemoConfig` default gets the method in its name
(`..._HealpixAnalyseConv`), after `_landbarrier` when the barrier is on.

In the Complete demo's **Study settings**, `tide_method = "healpix"` (default)
compares the shape of the tide with the depth record, with a model error
`tide_sigma_m`. `tide_method = "pedersen"` uses the tide likelihood of
[Pedersen et al. (2008)](https://doi.org/10.1139/f08-144)
(_Can. J. Fish. Aquat. Sci._ 65:2367), ported from the
[DTU / HMM geolocation MATLAB code](https://github.com/cliu3/hmm_smast/blob/dev/datalik/datalikelihood.m);
its error parameters are not calibrated yet. `tide_method = "harmonic"` is for a
fish that swims: it compares the M2 phase of multi-day harmonic constants of the
depth with each cell (options in `tide_harmonic_kwargs`). All three predict tides
from local harmonic constants directly on the HMM grid: install `.[notebooks,tide]`. See the
[tide methods guide](../docs/tide.rst) for when to use each.

The Complete demo also includes bathymetry and a two-sigma model. The
manual-sigma appendix uses a separate `comparison_track_modes` setting in both
demos; Viterbi with the appendix's large manually chosen sigma can require very
large transition tables.

## Run from a YAML configuration

The Base and Complete notebooks and the batch runner call the same analysis
stages. Run a preset from the repository root to compute and save trajectories
without starting Jupyter:

```bash
python notebooks/run_demo.py --config notebooks/base.yaml
python notebooks/run_demo.py --config notebooks/complete.yaml
```

Every choice of the demo is a setting of the YAML file. The script and
`pangeo_fish.demo` hold only what the library fixes, as named constants of
`pangeo_fish/demo.py`: the grid dimension (`DIMS`, `["cells"]`), the daily time step of
the tide likelihood and of its behaviour flags (`TIDE_TIME_STEP`, the step of the
daily tide store) and the share 0.5 of the upper limit of the sigma search that the
default `sigma_min_km` never exceeds (`SIGMA_MIN_UPPER_SHARE`). Two presets are provided:

- [`base.yaml`](base.yaml) is the simple configuration: the Base variant with only
  what a user plausibly changes (tag and where to read it, results folder, model,
  study area, HEALPix level). Everything else takes the defaults of
  `pangeo_fish.demo.DemoConfig`.
- [`complete.yaml`](complete.yaml) lists every setting of the Complete variant,
  grouped by section (tag data, run storage, ocean model, grid, emission terms,
  evidence switches, bathymetry, tide, movement and sigma, tracks). Each setting is
  commented with its unit (km, m, degrees) and, for a choice, its allowed values
  and what each one does. It also says which combinations are refused.

Print the choices with their allowed values (it needs no `--config`):

```bash
python notebooks/run_demo.py --list-choices
```

Choices include the convolution (`conv_method`), what the sigma search maximises
(`score`), how many sigmas are fitted (`sigma_split`, `sigma_search`), the evidence
used (`use_acoustic`, `use_bathymetry`, `use_tide`), the tide method and model, the
ocean model and the decoded tracks.

Other settings of the YAML file: the margin around `bbox` where the bathymetry is cut
(`bathy_margin_deg`, in degrees, at least 0, default 0.1), the time steps per chunk
(`chunk_time`, one value for the run store and the computation), whether the sigma
search and the states load the combined emission in memory (`in_memory`, default
`true`; `false` reads it from the run store one chunk along time at a time, for a run
that does not fit in memory, with `chunk_memory_limit`, default `2GiB`, as the largest
chunk along time allowed; the decoding of the tracks still loads it), the lower bound of
the sigma search (`sigma_min_km`, in km; `null` is half a cell, at least 0.6371 km)
and the public TPXO9 file read when `tide_model` is `tpxo9` (`tpxo9_url`). Lengths
carry their unit in the name (`initial_std_km`, `recapture_std_km`, `tolerance_km`,
`sigma_min_km`, `receiver_buffer_m`). A key that is left out takes its default; an
unknown key or a value outside the allowed list is refused with the allowed values
in the message. The notebooks keep the same names for the settings they expose.

`time_label` (default `auto`, as in `load_model` and `compute_diff`) says where the
time label of the model sits in its time step: `start`, `center`, `end`, or `legacy`
for the windows of earlier versions. `auto` uses the `time_bnds` of the model, else
the convention verified for the Copernicus dataset in the table of
[Time steps](../docs/time-steps.md). The global daily analysis/forecast
(`cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m`), the IBI hourly analysis/forecast
(`cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m`) and a `ref_url` store without
`time_bnds` are not in that table: the run stops with an error that asks you to set
`time_label` (read the convention from the documentation of the model; nothing is
guessed).

The Complete preset needs `pyfes` from conda-forge, as the Complete notebook
does. Copy a preset to change the tag, model, grid, input sources or run-store
location. Paths relative to the repository root are resolved from the current
working directory. Use `--output-root` to direct a run to scratch storage, for
example on Slurm, and `--summary` to write the decoded track counts as JSON.
Set up Copernicus authentication before running either preset.

`run_demo.py --report` (or `report: true` in the YAML file) also writes the figures
and the video of the run in its files folder, next to the Zarr store: the tag plot,
the tracks, the credible regions and `states.mp4`. `--no-report` turns it off. Three
keys control it: `report` (default `false` in `DemoConfig`, `true` in the presets),
`report_video` (make the video, the slowest part; needs `imageio[ffmpeg]`) and
`video_time_step` (data time steps between video frames, at least 1).

## Run with Papermill

Install the optional notebook tools in the same environment as your kernel.
The Complete demo also needs pyfes: install it from conda-forge first (PyPI has
no wheels, so `pip install -e '.[notebooks,tide]'` compiles it).

```bash
conda install -c conda-forge pyfes
python -m pip install -e '.[notebooks]'
mkdir -p executed
papermill notebooks/pangeo-fish-base-demo.ipynb executed/base-A19124.ipynb \
  -k python3 -p tag_name A19124 -p scratch_root ./results/base
papermill notebooks/pangeo-fish-complete-demo.ipynb executed/complete-A19124.ipynb \
  -k python3 -p tag_name A19124 -p scratch_root ./results/complete
```

To compare with the `pedersen` tide method, use a separate results folder.

```bash
papermill notebooks/pangeo-fish-complete-demo.ipynb executed/complete-pedersen-A19124.ipynb \
  -k python3 -p tide_method pedersen -p scratch_root ./results/complete-pedersen
```

The `parameters` cell contains serializable defaults. Papermill inserts overrides
immediately after this cell; subsequent cells derive quantities, output paths
and chunks from those values. Supply speeds as `maximum_speed_km_per_day` and
receiver distances as `receiver_buffer_m`. To override structured values such as
`bbox`, use a YAML file with Papermill's `-f parameters.yaml` option. See the
[Papermill parameterization guide](https://papermill.readthedocs.io/en/latest/usage-parameterize.html).
Changing the study area or resolution changes the scientific experiment; keep
the common defaults when comparing tags.

For Complete, set `bathy_url` to a consolidated GEBCO 2024 Zarr and
`tide_model_source` to a local copy or reachable URL of the demo TPXO9 TMD3
NetCDF. For example:

```yaml
bathy_url: /data/GEBCO_2024_CF.zarr
tide_model_source: /data/Subset_NS_EC_forTMD30_21_2_2025.nc
```

Use the notebook's `bathy_storage_options` for a Zarr mirror that needs options
such as `anon: true` or a custom S3 endpoint. In GitHub Actions, set the
`DEMO_BATHY_URL` and `DEMO_TIDE_MODEL_SOURCE` repository variables for reachable
copies of the same inputs. Omit the variables to use the notebook defaults.

For unattended jobs, run `copernicusmarine login` ahead of time. A job that
sets `COPERNICUSMARINE_CREDENTIALS_DIRECTORY` must place the saved file at
`$COPERNICUSMARINE_CREDENTIALS_DIRECTORY/.copernicusmarine/.copernicusmarine-credentials`.
The demos validate the configured login without prompting when they use
Copernicus Marine.

The public long-duration A18828 case is restricted to base-demo in CI:

```bash
papermill notebooks/pangeo-fish-base-demo.ipynb executed/base-A18828.ipynb \
  -k python3 -p tag_name A18828 -p scratch_root ./results/base
```

It uses the same settings and the entire available tag period. The initial
GitHub Actions trial is manual (`dataset_case: A18828-base`), with a 45-minute
execution-step limit and a 55-minute job limit, so runtime can be measured before
adding it to automatic checks. A19124 runs both demos. Per-cell timings, effective
settings, source hashes and partial notebooks are retained, including on failure.
CI uses the pinned image in `ci/notebook-image.txt` and installs with dependencies
using `pip install -e '.[notebooks]'`. Each job executes its notebook through
Papermill and runs its YAML preset through trajectory decoding in a separate
output directory.

Configure Copernicus Marine authentication in your environment before running;
never pass credentials as notebook parameters or commit them in parameter files.
The demo workflow uses the `DEMO_COPERNICUS_CREDENTIALS` Actions secret. It runs
the A19124 demos (about 5 minutes) on pushes and pull requests that touch
`pangeo_fish/` or the demo files and target `main` or `PRE_RELEASE`.
On a fork, the workflow also runs on branch pushes.
A new push cancels the older run of the same pull request or branch, except on
`main`, where the running check finishes (GitHub keeps only the newest
waiting run, so quick successive merges can skip an intermediate commit).
GitHub does not pass secrets to pull requests from forks: there the demo is
skipped with a warning and the job still succeeds, so a green check does not mean
the notebooks ran. Such changes are checked by the push run in the fork (it needs
Actions enabled and its own `DEMO_COPERNICUS_CREDENTIALS` secret) or by running
the workflow by hand.

The [archive](archive/README.md) contains historical experiments, not supported
demos for this release.
