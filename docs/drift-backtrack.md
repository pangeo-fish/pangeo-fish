# Where was the tag when it popped off? A Lagrangian backtrack

A tag that pops off, or is shed by a dead fish, drifts at the surface until it strands. When the record stops at that moment and the tag is found weeks or months later, the found position is _not_ the position of the animal: currents, wind and waves carried the tag there. [`pangeo_fish.drift`](api.rst) estimates the position at the pop-off by running particles **backward in time** from the found position (issue #292, "Geolocate the tag, not only the live fish"), and turns the cloud into a probability on the leaves of the grid, to be used as the final-position term (`final=`) of the HMM.

The module has no HMM in it. It needs `parcels>=4` (`pip install "pangeo-fish[drift]"`) only for `backtrack_drift`.

## The four steps

```python
from pangeo_fish import drift, leaf_terms

paths = drift.fetch_drift_forcing(
    "forcing",
    bbox={"longitude": (-3, 13), "latitude": (49.5, 60)},
    start="2022-08-10",
    end="2024-01-02",
)  # Copernicus Marine: NWS currents, L4 wind, Stokes drift; uses your copernicusmarine login
currents, wind, stokes = (
    xr.open_dataset(paths[k]) for k in ("currents", "wind", "stokes")
)

forcing = drift.prepare_drift_forcing(
    currents, wind, stokes, start="2022-08-13", end="2023-04-05", step="3h"
)

dates = pd.date_range(
    "2022-08-15 12:00", "2023-04-04 12:00", freq="5D"
)  # the unknown date of the stranding
particles = drift.backtrack_drift(
    forcing,
    found_lon,
    found_lat,
    dates,
    popoff,
    windage=(0.01, 0.04),
    diffusivity=10.0,
    n_particles=100,
)

pdf = drift.particles_on_leaves(
    leaves, particles["lon"], particles["lat"], particles["weight"], level=9
)
final = pdf["likelihood"]  # kind="likelihood": what emission_on_leaves(final=...) wants
```

## What the model does

- A particle moves with `current + Stokes drift + windage * wind(10 m)`, fourth-order Runge-Kutta, plus a random walk of uniform horizontal diffusivity (`DiffusionUniformKh`), backward in time (negative `dt`). The windage of each particle is drawn uniformly from a range (a few percent of the 10 m wind for a floating object).
- **The date of the stranding is unknown.** The particles are released at a set of candidate dates between the pop-off and the day the tag was found, each with a prior weight (`release_weights`). This is the largest source of uncertainty after a long drift: say how the dates and the weights were chosen, and compare at least a flat prior with one that favours an early stranding.
- A tag is found on a beach, which a 7 km model grid calls land. The particles start in the water cells within `start_radius_km` of the found position, with a Gaussian weight (`start_sigma_km`).
- A step into a land cell is not taken, so the particles slide along the coast; a particle that leaves the domain of the forcing is deleted and its weight is reported as `lost` (the mass that cannot be placed). Make the forcing area wide enough that the lost share is small, or read the `lost` as mass outside the zone.
- Parcels moves the particles in degrees on its own spherical mesh (default radius 6366707 m, the authalic radius of WGS84). The only other geometry is the cell lookup of `particles_on_leaves`, with `healpix_geo` on the ellipsoid of the leaf set (`"WGS84"`).

## From particles to leaves

`particles_on_leaves` counts the weighted particles in the cells of one coarse HEALPix `level` (default 9, about 13 km) and spreads the mass of each cell uniformly over the _water_ of the leaves it contains (leaf area times the water share, no mass on blocked leaves). Coarse and fine leaves are treated alike, and the Monte Carlo noise of a few thousand particles is smoothed to the size of a cell. The result has

- `mass`: probability of each leaf. It sums to `1 - attrs["outside_mass"]`: the mass in cells the leaves do not cover (outside the zone, land) is reported, not renormalised away;
- `likelihood`: mass per water area, normalised to sum 1, `kind="likelihood"`: what `emission_on_leaves(..., final=...)` accepts (a `kind="mass"` is refused there, it would over-weight the big leaves);
- `water_area`.

## What it is not

The cloud is a model of the drift, not a measured position. Its width is dominated by the unknown stranding date and by the windage; a 7 km reanalysis with a daily surface current does not resolve the coast, the tides or the Stokes-drift gradient near it. Report the width (`r50`, `r90` of the cloud) and the sensitivity to the windage and the stranding date together with the pdf.
