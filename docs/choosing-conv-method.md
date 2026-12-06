# Choosing the movement model (`conv_method`)

In each simulation time step the fish can move. `pangeo-fish` models this move as a Gaussian step. The width of this step is `sigma`. The convolution (`conv_method`) is the code that applies this step to the probability map.

Pick it in `optimize_pdf(..., conv_method="...")`. If you do nothing, you get `FFTConv`.

## Sigma in kilometres

Sigma is the distance a fish moves in one time step, in km (earlier versions of pangeo-fish took radians: see {doc}`how-likelihoods-are-built`). The methods have limits in cells, so you need both units.

One cell is `sqrt(pi/3) / 2**level` radians wide (the convention used in the checks). With the Earth radius of 6371 km this gives:

| HEALPix level | Cell size (km) |
| ------------- | -------------- |
| 8             | 25.5           |
| 9             | 12.7           |
| 10            | 6.37           |
| 11            | 3.18           |
| 12            | 1.59           |

So at level 10, sigma = 4 cells is about 25 km per step.

What the library receives: `HealpixAnalyseConv` and `HealpixAnalyseLargeConv` get the width in metres (`sigma_m`). `FFTConv` (the default) and `LargeHealpixConv` convert it to radians with the legacy conversion of `pangeo_fish.hmm.legacy_radians` (exact on a sphere, an approximation on WGS84); these two are to be replaced by `healpix-analyse` (issues #258, #259 and #270). See {doc}`how-likelihoods-are-built`.

## `HealpixConv` has been removed

`conv_method="HealpixConv"` (class `Gaussian1DHealpix`, package `healpix-convolution`) was removed (issues #258 and #270; `healpix_convolution` also fails to import with xarray 2026.12.0). It raises a `ValueError`: use `conv_method="HealpixAnalyseConv"` (healpix-analyse). Parameters files that name `Gaussian1DHealpix` are refused the same way. The kernels are not identical for the same sigma, so refit sigma.

## Quick choice

| Your case                                                   | Use                                       |
| ----------------------------------------------------------- | ----------------------------------------- |
| Most runs (default)                                         | `FFTConv`, `projection="conservative"`    |
| Fish that move little per step                              | `HealpixAnalyseConv`                      |
| Islands, headlands, narrow channels                         | `HealpixAnalyseConv`, `land_barrier=True` |
| Domain larger than 10 degrees radius                        | `HealpixAnalyseLargeConv`                 |
| Rivers or estuaries narrower than a cell (mixed-level grid) | `HealpixAnalyseMixedConv`                 |

## 1. Supported by measurements

All numbers below come from the demo tag A19124 at level 10. Sigma was tested from 1 to 32 cells (about 6 to 204 km per step). The "cost" is the value the optimiser minimises.

### Default: `FFTConv` with `projection="conservative"`

Use this unless you have a reason not to. Why:

- It follows the direct sum closely. Its cost differs from the direct sum by less than 1 % at every sigma where both were run (1, 2, 3, 4, 6 and 8 cells). Across a face boundary, the largest difference to the direct sum is 2.8e-3, for a direct peak of 1.76e-2.
- It is smooth in sigma (see below).
- It is fast: 0.07 to 0.46 s per cost evaluation, and about 800 MB of memory, for every sigma tested.

Limit: the domain must fit in a radius of 10 degrees (one tangent plane). A larger domain stops with this error: "FFTConv cannot handle this domain: its radius is X degrees, above the limit of 10 degrees". The Japan box in the checks needs 15.5 degrees and stops this way.

### The backward pass uses the transpose of the movement operator

The operators of `FFTConv`, `LargeHealpixConv` and `HealpixAnalyseLargeConv` are not symmetric (relative asymmetry max |A - A^T| / max A of 0.5 to 1 on a coastal level 10 patch), and neither is `HealpixAnalyseConv(normalization="source")` (0.1 to 0.3). The smoother applies the transpose of the movement operator in its backward pass for every method (`predict_backward` of each predictor). `HealpixAnalyseConv` with the default `full_disc` normalisation are symmetric to about 1e-4 relative, so the transpose changes their results at the 1e-5 level.

Smoothed states computed with earlier versions, which applied the forward operator again in the backward pass, are different. Likelihood and fitted sigma are not (the forward pass is unchanged). Measured on tag A19845 (level 11, 36 time steps): with the fitted sigma (a fraction of a cell) the total variation distance per time step is below 1.3e-6 for `FFTConv` and below 1.1e-3 for `LargeHealpixConv`, and the mean track moves by less than 10 m. With a sigma of about 2 cells it is 0.017 to 0.028 per step, the mean track moves by up to 0.15 km and the mode track by up to 8 km at a few time steps. Larger sigma gives larger changes (up to 0.3 for the Down/Up methods on a synthetic coastal patch).

### Fish that move little per step

`HealpixAnalyseConv` computes the direct sum. It is exact, but its cost grows fast with sigma. Measured (default `normalization`, no barrier):

| Sigma (cells) | km (level 10) | Time (s) | Memory       |
| ------------- | ------------- | -------- | ------------ |
| 1             | 6.4           | 3.29     | not measured |
| 2             | 13            | 10.97    | not measured |
| 3             | 19            | 20.87    | not measured |
| 4             | 25            | 34.71    | not measured |
| 6             | 38            | 82.2     | 13.2 GB      |
| 8             | 51            | 141.8    | 18.9 GB      |

The times for 1 to 4 cells were taken while other jobs were running, so read them as rough values.

From sigma = 6 cells on, the operator has many millions of entries. Above 8 cells the checks skipped it (operator over 5e7 non-zeros, at 12 cells and above about 3e8). Use it for small steps only.

### Islands, headlands, narrow channels

Use `HealpixAnalyseConv` with `land_barrier=True`. The kernel is then measured through water and no probability crosses land. `FFTConv` and `HealpixAnalyseLargeConv` cannot do this. The barrier makes it slower: with `normalization="source"` it took 6.23, 24.19, 63.1 and 131.57 s at sigma 1, 2, 3 and 4 cells (6 to 25 km). Larger sigma was skipped (same size limit).

### Domain larger than 10 degrees radius

Use `HealpixAnalyseLargeConv`. It has no domain limit, but it has a minimum sigma between 2 and 3 cells (13 to 19 km at level 10; the healpix-analyse documentation gives about 2.2 cells, and the exact limit depends on the patch). Below that it raises an error and suggests `HealpixAnalyseConv`. It also has a maximum sigma of about 31 cells at level 10 (about 200 km; the exact limit depends on the place). Above that it raises an error. A larger `patch_depth` in `LargeGaussianHealpixAnalyse` doubles this limit, but the first build is slower. In the checks it failed at 1 and 2 cells and ran from 3 cells on. It runs in 0.28 to 5.5 s.

It deviates from the direct sum. At 8 cells (51 km) its cost is 36.20, against 32.82 for the direct sum, a difference of about 10 %. At 6 cells it is 35.72 against 35.21. The direct sum was not run for larger sigma, so the deviation there is not known.

### Sigma optimisation and smoothness

The optimiser looks for the sigma with the lowest cost. This works only if the cost changes smoothly with sigma. The methods that go through coarser levels (`LargeHealpixConv` and `HealpixAnalyseLargeConv`) do not: their cost moves in steps or bumps. The previous up/down implementation gave the identical cost 32.18293 at sigma = 2 and 3 cells, and 33.53 and 33.54 at 4 and 6 cells. The optimiser can stop at a wrong value on such a plateau. The current versions are better but still leave the smooth curve, for example at 8 cells.

`FFTConv` (conservative) and the direct sum change smoothly and stay together:

| Sigma (cells)                     | 1     | 2     | 3     | 4     | 6     | 8     | 12      | 16      | 24      | 32      |
| --------------------------------- | ----- | ----- | ----- | ----- | ----- | ----- | ------- | ------- | ------- | ------- |
| `FFTConv`                         | 26.89 | 28.55 | 30.19 | 31.90 | 35.25 | 32.56 | 28.06   | 24.96   | 22.77   | 22.99   |
| `HealpixAnalyseConv` (direct sum) | 26.87 | 28.33 | 30.03 | 31.78 | 35.21 | 32.82 | not run | not run | not run | not run |
| `HealpixAnalyseLargeConv`         | error | error | 32.12 | 33.05 | 35.72 | 36.20 | 29.94   | 25.21   | 21.52   | error   |
| `LargeHealpixConv`                | 74.57 | 36.34 | 32.09 | 33.01 | 35.92 | 35.04 | 29.00   | 24.53   | 21.11   | 21.17   |

The `HealpixAnalyseLargeConv` row was measured before healpix-analyse 2026.11.1. Since that version, 32 cells is above its maximum sigma and gives an error (it gave 20.50 before). The other values of the row were not measured again.

Prefer `FFTConv` when the optimiser must find sigma.

### Mass lost on land

With the default `normalization="full_disc"`, probability that falls on land or leaves the domain is lost. The loss enters the cost. With `normalization="source"` (`HealpixAnalyseConv` only) the total is kept. Choose it if you want the loss to stay out of the cost.

For `FFTConv`, `projection="conservative"` keeps the total at 1.00000 in the boundary check. `projection="average"` gave 1.04133 there (0.99422 in the control), so the total drifts. This is why conservative is the default.

## 2. Not yet verified

- Long-distance migrants. `FFTConv` stops at 10 degrees radius. The accuracy of `HealpixAnalyseLargeConv` was measured only up to the sigma above. Splitting the domain into smaller patches is not implemented.
- Islands combined with large steps. The direct sum runs out of memory, and no method does both today.

## 3. Mixed-level grids: `HealpixAnalyseMixedConv`

Fish that enter rivers narrower than one cell need leaves of several levels: coarse in the open sea, fine in the river. Such a grid is a dataset with a `zuniq` coordinate on the dimension `cells` (the level is coded in the id). `HealpixAnalyseMixedConv` is the only method for it, and a `zuniq` grid refuses every other `conv_method`. The predictor is `GaussianMixedHealpixAnalyse`; the operator comes from `multiorder_filter_operator` of `healpix-analyse` and is built on WGS84 (`ellipsoid="WGS84"`, read from the attribute of `zuniq`; `"sphere"` is for regression tests and warns).

What the leaf set holds: `zuniq` (unique, ascending: use `.sortby("zuniq")`), `mask` (bool, `False` is land), and optionally `wet_fraction` (on `cells`, in (0, 1]) and the pairs of leaves joined by water, `water_contact_from` and `water_contact_to` (zuniq ids on the dimension `water_contacts`). The workflow helpers check the leaf set and that every term is on the same leaves in the same order; nothing is reordered silently.

Arguments of `optimize_pdf` and `create_parameters` (and of `compute_states` and `decode_trajectories`, which read them back from the parameters of the run, never from today's defaults):

| Argument            | Default                                                                             | Meaning                                                                                                                                                                                                                                                                                                                                                                        |
| ------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `land_handling`     | `"lattice"`                                                                         | `"lattice"`: the lattice correction, dry leaves are in the set and blocked (`blocked=~mask`). `"none"`: no correction, the weights come from uncorrected graph distances. See below.                                                                                                                                                                                           |
| `shortest_path`     | `"scipy"`                                                                           | The shortest-path search through water (`"builtin"` is about four times slower).                                                                                                                                                                                                                                                                                               |
| `max_step_km`       | `None`                                                                              | Hard cap on the kernel radius per time step, in km. The distances through water are then computed once and every sigma reuses them. The upper bound of sigma is lowered to it. Without it the radius is `truncate` times sigma and every new sigma is a full build.                                                                                                            |
| `kernel_cache_size` | at least 3; the number of sigmas K, or K + 1 for the joint search in `optimize_pdf` | How many sigmas keep their operator (and its transpose, made for the backward pass). The joint search changes one sigma at a time, so an evaluation needs the K sigmas in use and the trial one: with K the least recently used operator is dropped while still needed and is rebuilt (103 builds instead of 75 for K = 4). `compute_states` and `decode_trajectories` need K. |

Units: sigma is a distance in km per time step, as for the other methods, and goes to the library in metres (`sigma_m = 1000 * sigma`). No Earth radius is involved. The normalisation is `"source"` (the weights that leave a leaf sum to 1, so the mass is kept); it is set for you.

Cost (measured by the planning study on the archived `o15_hyb` leaf set, a single sigma, `shortest_path="scipy"`, **on the sphere; not yet re-measured on WGS84**). At sigma 20 km per step: 15.8 thousand leaves without land (`"none"`) took 17 s and 4.7 GB at peak (35.8 million entries); 19.0 thousand leaves with the lattice took 109 s and 14.2 GB (42.3 million). At sigma 50 km: 44 s and 13 GB (102 million) against 272 s and 20 GB (127 million). The operator of each sigma is kept in memory (about 5 GB at 127 million entries, estimated), so a joint search over several sigmas on a large leaf set is slow and heavy without `max_step_km`; the run logs this once.

**Applying the operator (`csr_backend`).** Each operator is turned once into a CSR sparse matrix (`healpix_analyse.filter_operator_csr`), applied by a matrix-vector product at every time step; the backward pass uses a second CSR built directly from the operator. `csr_backend="scipy"` (the default) runs on one thread and works everywhere. `csr_backend="torch"` multiplies with `torch.mv` on several threads and is faster (about 0.015 s per step with 8 threads, against 0.40 s for the old gather on 59 million entries; `"gather"` is that old path, kept for comparison). The three give the same results to rounding. Float32 inputs are computed in float64 and cast back, so a matrix is never stored twice.

The default is not `"torch"` because of an OpenMP conflict: a numpy from conda-forge and a pip torch each bring their own OpenMP runtime, and when numpy is imported first (as `pangeo_fish` does), `torch.mv` with two or more threads can crash the process (exit code 139, `OMP: Error #179`). To use `"torch"`: import torch before numpy in your script or notebook, or install both from the same channel so they share one runtime. Choose the number of threads before the run with the environment variable `OMP_NUM_THREADS` (set it before Python starts) or `torch.set_num_threads(n)`; with one thread torch is no safer than scipy and not faster. If a run dies with `OMP: Error #179`, go back to `"scipy"`.

Limits:

- CPU only (numpy, scipy). The code accepts no GPU: `device="cuda"` raises a `ValueError`.
- `decode_trajectories` offers `track_modes=["viterbi_healpix"]` only (the decoder runs on the same operators); `"mean"`, `"mode"` and the sigma-free `"viterbi"` are refused.
  The decoder reads the same operators as the filter but scores a path on densities with the shape of the kernel: the release is divided by the water area of the leaf, and a move from leaf `j` to leaf `i` scores `(A[i, j] / w[i]) / (A[j, j] / w[j]) = g(d[i, j]) / g(d[j, j])` (`w` water area, `g` the Gaussian of the distance through water). The normalisation that keeps the mass on the water (`Z[j]`, land reflects) cancels, so staying scores 1 in every leaf, as with the uniform `full_disc` kernel: neither a coarse leaf (more mass) nor a confined leaf (dead end, little water) attracts the track.
- A sigma that is small compared to the water leaves gives an operator that leaves a leaf almost alone: `optimize_pdf` reports these stuck leaves, see "Stuck leaves" below.
- A sigma above `max_step_km` raises an error.

### Outputs on a mixed grid: mass, density, stuck leaves, the end constraint

**Mass and density.** On a mixed grid `states` is the probability MASS of each leaf (it sums to 1 at each time step). A coarse leaf holds more mass than a fine one for the same probability per area, so the mass cannot be compared between leaves of different sizes on a map. `compute_states` therefore also gives `states_density` = `states` / area of the leaf, in km-2 (`units: "km-2"`), with the area from `healpix_analyse.leaf_area` on the ellipsoid of the leaf set; density times area gives the mass back. It has the same dimensions as `states` and is stored with it in the `states` step of the run. Map the density, not the mass: `pangeo_fish.visualization.states_to_plot` picks `states_density` on a mixed grid and `states` on a uniform one, and `plot_distributions` draws it. `open_distributions` regrids a mixed run to 2D by giving each grid point the value of the leaf that contains it (`healpix_analyse.leaves_containing`; points in no leaf are NaN), so its dataset has `states_density` and no `states` (copying a mass would be wrong), with the attribute `mixed_grid` = 1. On a uniform grid all cells have the same area, so the default output is unchanged (no `states_density`); `compute_states(..., density=True)` adds it there too.

**Stuck leaves.** On a mixed grid a sigma that is small compared to the coarse water leaves leaves them stuck: the weight to the neighbouring leaves is `exp(-0.5 (d / sigma)^2)` times an area factor, so when the distance `d` through water to the nearest leaf is a few sigmas or more, almost nothing leaves the leaf in one step, and, because the weights fall off like a Gaussian, hardly more in several steps. The kernel radius `truncate * sigma` is only the cut: a leaf is effectively stuck well before the radius falls below `d`. The distance `d` is the one the kernel uses (through water, lattice corrected), not the distance between leaf centres (`healpix_analyse.leaf_spacing`), which counts land leaves as neighbours and so can be much shorter.

`pangeo_fish.mixed.stuck_leaves(kernels, sigma_km=...)` (or `stuck_leaves(operator, leaves)`) measures it on the operator that the HMM uses: for each water (non-blocked) leaf, the mass that leaves it in one step is 1 minus the diagonal (self) weight of its column of the forward operator `A` (`leaving_mass`); a leaf is stuck when that is below `STUCK_LEAVING_MASS` (1 %). The result has the counts per level (`stuck_by_level`), the share of the water area (`healpix_analyse.leaf_area` times `wet_fraction`, the water area of the stuck leaves over that of all water leaves) that is stuck (`stuck_area_share`) and `max_stuck_level`. It is one pass over the weights of an operator that exists already, so a user can check a sigma before fitting at the cost of one operator build.

`optimize_pdf` does not change the search range (`sigma_min` stays 0.6371 km, see `how-likelihoods-are-built.md`). After the fit it runs the diagnostic for every sigma used, fitted and fixed (`fixed_sigma_km_per_day` is converted to km per time step first: `x * sqrt(step / 1 day)`), reusing the kernel cache, and records it in `params["stuck_leaves"]`, one entry per predictor value (a string key; with `sigma_bounds`, one per behaviour; `fixed` says whether the sigma was held fixed). One `UserWarning` per call lists the sigma, the stuck leaves per level and the share of the water area of each sigma that has some.

What to do: the leaf set must be fine where the fish moves (a coarse water leaf is stuck at a sigma well below its width), or the sigma bound must be larger. `max_step_km` does not prevent it: it fixes the radius, but the weights stay `exp(-0.5 (d / sigma)^2)`, which is negligible for a sigma much smaller than `d`.

**The end constraint.** A known final position (`final`, from the recapture position and its uncertainty: on a uniform grid a value per cell, on a mixed grid the mean likelihood within each leaf, `gaussian_likelihood_on_leaves`; `emission_on_leaves` refuses a `final` marked `kind="mass"`, which would over-weight the big leaves) is multiplied into the LAST time step of `pdf` by `combine_emission_pdf`. The forward filter, the backward pass and the Viterbi decoder all read the combined `pdf` (the decoder sees the recapture only through its last slice), so the decoded track ends in the support of `final`, and the last `states` is the forward state before `final` is applied, times `final`, normalised (`final` is applied once, in `pdf`; the last smoothed state equals the last forward state computed from that `pdf`). Nothing else is needed in `compute_states` or `decode_trajectories`.

**The initial step.** `initial` (the release) is state 0 as given: the filter does not multiply it by the first emission (`emission[0]`), which enters only the normalisation of step 0 in the score. With a fixed sigma the smoothed states do not depend on `emission[0]` at all, not even for a spread `initial` (for example the usual normal around the release position): `emission[0]` enters only the normalisation of step 0 in the score. With two leaves at 0.5 / 0.5 and `emission[0]` = 0.9 / 0.1 there, the posterior at step 0 stays proportional to 0.5 / 0.5 times the backward information, not to 0.9 / 0.1, and a leaf in the support of `initial` that `emission[0]` excludes is kept. The result could differ only if `emission[0]` were multiplied into `initial` (and renormalised) before the smoothing. To use the first observation, multiply it into `initial` and renormalise before the run.

`"lattice"` (the default) is the setting to use. On a one-level leaf set it agrees with the uniform `HealpixAnalyseConv(normalization="source")` to about 0.3 % of the largest weight. `"none"` uses uncorrected graph distances: it differs from the uniform operator by about 10 % of the largest weight and fits a sigma 2 to 4 % higher, so its sigmas are not comparable with those of uniform-grid runs. These numbers were measured on a 49-leaf level-7 test set only. `"none"` is also about 6 times faster in the cost measurement above. `HealpixAnalyseConv` with `land_barrier=True` (section "Islands, headlands, narrow channels") is the single-level counterpart and is unchanged.

## Running on a GPU (`device`)

`optimize_pdf` and `compute_states` accept `device="cpu"` (the default), `device="cuda"`, or an indexed device such as `device="cuda:0"`. You can also pass a corresponding `torch.device` object. A CUDA device runs the convolution on a GPU and requires the CUDA build of PyTorch. See [Installation](installation.md).

| `conv_method`             | Runs on a GPU               |
| ------------------------- | --------------------------- |
| `FFTConv`                 | yes                         |
| `LargeHealpixConv`        | yes                         |
| `HealpixAnalyseLargeConv` | yes                         |
| `HealpixAnalyseConv`      | no: CPU only (numpy, scipy) |
| `HealpixAnalyseMixedConv` | no: CPU only (numpy, scipy) |

- A CPU-only method with a CUDA device raises a `ValueError`.
- `device="cuda"` without a CUDA device raises a `RuntimeError` before the data are loaded.
- The convolution returns NumPy arrays on the CPU.
- Pass `device` to each call. The device recorded in the parameters of the run describes the machine of the optimization; it is never used to rebuild the estimator.
- `decode_trajectories` runs on the CPU. It uses the computed states for mean and modal tracks and runs Viterbi directly on the emission.

The GPU tests run only when PyTorch sees a CUDA device. The CI has no GPU, so they are skipped there.

## Last word

How well small regional temperature differences pin down the position depends on the observation (emission) model and the reference model, not on the convolution. See [Choosing a Copernicus Marine ocean model](copernicus-models.md) for the reference model.
