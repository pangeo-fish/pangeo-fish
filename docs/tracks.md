# Which track to use

`decode_trajectories(track_modes=[...])` turns the states of a run into tracks,
written to `tracks/<mode>` of the run. The mode names mean the same on a uniform
grid and on a mixed-level grid (a `zuniq` coordinate), with the exceptions in the
table. Each track group records `track_mode` and `track_input` (`states`, or
`emission and movement kernels`) in its attributes.

| mode                  | reads           | what it is                                                                                                                                                            | grids                                  |
| --------------------- | --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| `"mean"`              | states          | the mean of the cell or leaf centres, weighted by `states`                                                                                                            | uniform, mixed                         |
| `"mode"`              | states          | per step the most probable place: the cell with the largest `states`; on a mixed grid the leaf with the largest density, `states` over the water area of the leaf     | uniform, mixed                         |
| `"viterbi"`           | emission, sigma | the Viterbi decoding of `pangeo_fish.hmm.decode.viterbi`                                                                                                              | uniform                                |
| `"viterbi_healpix"`   | emission, sigma | the most probable path of the model (MAP), with the HEALPix kernels; on a mixed grid on densities                                                                     | uniform, mixed                         |
| `"viterbi_posterior"` | states, kernels | the best line through the posterior: maximises the sum over time of `log(states_density)` over the paths whose moves stay inside the support of the movement operator | mixed (uniform: `NotImplementedError`) |

Only what a mode needs is read: the states for `mean`, `mode` and
`viterbi_posterior`; the emission, the parameters and the movement kernels for the
Viterbi modes (the estimator is built once, and not at all for `mean` and `mode`).

## mean

The weighted mean of the centres is a point of the posterior cloud, not a place
the fish was at: with a bimodal cloud it lies between the two parts, possibly on
land, and its steps can be shorter or longer than a fish moves. It is a good
summary of where the probability is, and a poor trajectory. On a mixed grid the
longitudes are taken relative to the most probable leaf of the step, so that a
cloud across the 0 or 180 degree meridian is not averaged across the globe.
(The uniform `mean` is unchanged and does not do this.)

## mode

The most probable place at each step, step by step. Consecutive points are
independent: the track can jump between two parts of the cloud. On a mixed grid the
masses of leaves of different sizes are not comparable (a coarse leaf holds more
mass than a fine one at the same density), so the mode is taken on the density,
`states` divided by the water area of the leaf (leaf area times `wet_fraction`, the
area the movement kernel gives a target leaf). This is not the `states_density`
variable of `compute_states`, which divides by the whole leaf area; they differ
where a leaf is partly land.

## viterbi_healpix: the most probable path of the model

The single most probable sequence of places given the model. It is connected (every
move has a weight in the movement operator), and it is a MAP path: it maximises the
probability of the whole path, not the probability of the place at each step.

On a mixed-level grid with the mass-conserving kernel (`normalization="source"`) the
MAP path can stay for weeks in confined water, for example the dead end of an
estuary. The fish that is there stays there with a weight that is the largest of
the leaf set: the self transition density is 1/Z, where Z is the water area that can
be reached in one step, and Z is small in a dead end. Meanwhile the posterior of
that leaf can be near zero (1e-93 of the step maximum in one real case): few paths
lead there, and the MAP path is one of them. This is a property of the MAP path, not
a bug of the decoder.

## viterbi_posterior: one line through the posterior

Takes the posterior as given (the states already hold the forward and the backward
information) and finds the connected line that goes through its high-density part:
the path that maximises `sum_t log states_density(t, i_t)`, where every move
`i_(t-1) -> i_t` is inside the support of the movement operator of the step (the
non-zero entries of the operator of that step's sigma, with several sigmas as in
`viterbi_healpix`). The weights of the operator are not used, so a confined leaf has
no advantage. A leaf of zero density cannot be on the path, and an error says so if
no path stays in the support.

Use it when you want a track that follows the posterior and is physically possible
(it never makes a move the model forbids), and `viterbi_healpix` when you want the
MAP path of the model. The density is `states` over the water area of the leaf, as
for `mode`.

## Which one

- A map of where the fish probably was: the states themselves, or a credible region.
- A single trajectory for a figure or for speeds and distances: `viterbi_posterior`
  on a mixed grid; `viterbi_healpix` on a uniform grid. Check the distances
  (`speed`, `distance` columns): `mean` and `mode` give steps that no kernel produced.
- The most probable path of the model, and its probability: `viterbi_healpix`.
- A centre of the cloud: `mean`.
