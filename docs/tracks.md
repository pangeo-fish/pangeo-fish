# Which track to use

`decode_trajectories(track_modes=[...])` turns the states of a run into tracks,
written to `tracks/<mode>` of the run. The mode names mean the same on a uniform
grid and on a mixed-level grid (a `zuniq` coordinate), with the exceptions in the
table. Each track group records `track_mode` and `track_input` (`states`, or
`emission and movement kernels`) in its attributes.

| mode                  | reads           | what it is                                                                                                                                                               | grids                                  |
| --------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------- |
| `"mean"`              | states          | the mean of the cell or leaf centres, weighted by `states`                                                                                                               | uniform, mixed                         |
| `"mode"`              | states          | per step the most probable place: the cell with the largest `states`; on a mixed grid the leaf with the largest density, `states` over the water area of the leaf        | uniform, mixed                         |
| `"viterbi"`           | emission, sigma | the Viterbi decoding of `pangeo_fish.hmm.decode.viterbi`                                                                                                                 | uniform                                |
| `"viterbi_healpix"`   | emission, sigma | the highest-scoring path using the emission and HEALPix movement kernels                                                                                                 | uniform, mixed                         |
| `"viterbi_posterior"` | states, kernels | the best line through the posterior: maximises the sum over time of `log(posterior_density)` over the paths whose moves stay inside the support of the movement operator | mixed (uniform: `NotImplementedError`) |

The helper opens the states once for `mean`, `mode`, and `viterbi_posterior`.
Each decoder may read the chunks it needs. On mixed grids the emission also
provides the leaf metadata. Viterbi modes use the emission and share one
estimator built from the run parameters.

## mean

The weighted mean of the centres is a point of the posterior cloud, not a place
the fish was at: with a bimodal cloud it lies between the two parts, possibly on
land, and its steps can be shorter or longer than a fish moves. It is a good
summary of where the probability is, and a poor trajectory. On a mixed grid the
longitudes are taken relative to the most probable leaf of the step, so that a
cloud across the 0 or 180 degree meridian is not averaged across the globe. The
mass on blocked (land) leaves is left out of the mean and of that anchor; an error
says so if a step has no mass on a water leaf.
(The uniform `mean` is unchanged and does not do this.)

On a mixed grid `mean`, `mode` and `viterbi_posterior` need at least two time steps
in the states: a trajectory has two positions or more.

## mode

The most probable place at each step, step by step. Consecutive points are
independent: the track can jump between two parts of the cloud. On a mixed grid the
masses of leaves of different sizes are not comparable (a coarse leaf holds more
mass than a fine one at the same density), so the mode is taken on the density,
`states` divided by the water area of the leaf (leaf area times `wet_fraction`, the
area the movement kernel gives a target leaf). This is not the `states_density`
variable of `compute_states`, which divides by the whole leaf area; they differ
where a leaf is partly land. Mixed mode raises an error if a step has no
unblocked leaf with positive finite density.

## viterbi_healpix: an emission-based path

This mode scores each path using the initial distribution, the subsequent
emission likelihoods and the movement kernels. Every move must have positive
weight in the kernel for its step.

On a mixed grid the decoder (since
[#425](https://github.com/pangeo-fish/pangeo-fish/pull/425)) divides the initial
mass by the leaf's water area, and for a move from leaf `j` to leaf `i` it scores
the transition density relative to the source's self-transition density:

```text
S[i, j] = (A[i, j] / w[i]) / (A[j, j] / w[j])
```

Here `w` is the leaf area times its wet fraction. The ratio cancels the source
normalization, so staying has a score of 1 in every water leaf. Emission values
are likelihoods and enter unchanged. The forward filter and smoother still use
the original movement weights. Without this ratio (with `A[i, j]` as
it is, or `A[i, j] / w[i]`) a coarse leaf (more mass) or a confined leaf (a large
self-transition weight) would attract the track. Re-decoding a mixed-grid run made
before #425 can therefore change its `viterbi_healpix` track.

## viterbi_posterior: one line through the posterior

Takes the posterior as given (the states already hold the forward and the backward
information) and finds the connected line that goes through its high-density part:
the path that maximises `sum_t log states_density(t, i_t)`, where every move
`i_(t-1) -> i_t` is inside the support of the movement operator of the step (the
non-zero entries of the operator of that step's sigma, with several sigmas as in
`viterbi_healpix`). The weights of the operator are not used, so a confined leaf has
no advantage. A leaf of zero density cannot be on the path, and an error says so if
no path stays in the support. The public helper requires identical ordered
timestamps in the states and emission, with at least two timestamps to build
a trajectory. The array decoder can return a single point for a one-step window.

Use it when you want a track that follows the posterior and is physically possible
(it never makes a move the model forbids), and `viterbi_healpix` when you want the
path scored using the emission and movement kernel. The posterior density is
`states` over the water area of the leaf, as
for `mode`.

## Which one

- A map of where the fish probably was: the states themselves, or a credible region.
- A single trajectory for a figure or for speeds and distances: `viterbi_posterior`
  on a mixed grid; `viterbi_healpix` on a uniform grid. Check the distances
  (`speed`, `distance` columns): `mean` and `mode` give steps that no kernel produced.
- The path scored directly from the emission and movement kernel: `viterbi_healpix`.
- A centre of the cloud: `mean`.
