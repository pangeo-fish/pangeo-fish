import itertools

import dask
import dask.array as da
import healpix_geo.nested as hgn
import numba
import numpy as np
import xarray as xr
from scipy.special import logsumexp

from pangeo_fish.distributions import gaussian_kernel


def mean_track(X, coords=["latitude", "longitude"]):
    probabilities = X["states"]
    dims = list(
        set(itertools.chain.from_iterable(probabilities[name].dims for name in coords))
    )
    grid = probabilities.reset_coords(coords).get(coords)
    return grid.weighted(probabilities).mean(dim=dims)


def modal_track(X, coords=["latitude", "longitude"]):
    probabilities = X["states"].drop_vars("cell_ids")
    dims = list(
        set(itertools.chain.from_iterable(probabilities[name].dims for name in coords))
    )
    (indices,) = dask.compute(probabilities.argmax(dim=dims))

    return xr.Dataset(
        {name: probabilities[name][indices] for name in coords}
    ).reset_coords(coords)


@numba.njit
def kernel_overlap(pos, shape, kernel_shape):
    px, py = pos
    xmax, ymax = shape
    kx, ky = kernel_shape

    a_xmin = max(px - kx // 2, 0)
    a_xmax = min(px + kx // 2 + 1, xmax)
    a_ymin = max(py - ky // 2, 0)
    a_ymax = min(py + ky // 2 + 1, ymax)

    k_xmin = max(0 - px + kx // 2, 0)
    k_xmax = min(xmax - px + kx // 2, kx)
    k_ymin = max(0 - py + ky // 2, 0)
    k_ymax = min(ymax - py + ky // 2, kx)

    return ((a_xmin, a_xmax), (a_ymin, a_ymax)), ((k_xmin, k_xmax), (k_ymin, k_ymax))


@numba.njit
def kernel_state_metric(previous_state_metric, previous_positions, pdf, kernel):
    possible_positions = previous_state_metric != -np.inf

    # output arrays
    state_metric = np.full_like(previous_state_metric, fill_value=-np.inf)
    positions = np.full_like(previous_positions, fill_value=-1)

    # actual processing
    nx, ny = pdf.shape
    for x in range(nx):
        for y in range(ny):
            # skip if unreachable
            if not possible_positions[x, y]:
                continue

            # compute overlap
            (ax, ay), (kx, ky) = kernel_overlap((x, y), pdf.shape, kernel.shape)

            # current branch metric
            branch_metric = (
                pdf[ax[0] : ax[1], ay[0] : ay[1]] + kernel[kx[0] : kx[1], ky[0] : ky[1]]
            )

            # current state metric
            new_state_metric = branch_metric + previous_state_metric[x, y]

            # write the result
            region = state_metric[ax[0] : ax[1], ay[0] : ay[1]]

            mask = new_state_metric > region

            state_metric[ax[0] : ax[1], ay[0] : ay[1]] = np.where(
                mask, new_state_metric, region
            )
            positions[ax[0] : ax[1], ay[0] : ay[1]] = np.where(
                mask, x * ny + y, positions[ax[0] : ax[1], ay[0] : ay[1]]
            )

    return state_metric, positions


def viterbi(emission, sigma):
    """
    Parameters
    ----------
    emission : xarray.Dataset
        The emission probability dataset containing land mask and initial
        probabilities and the pdf.
    sigma : float
        The coefficient of diffusion in pixel

    Returns
    -------
    state_metrics : xarray.DataArray
        The evolution of state metrics over time
    positions : xarray.DataArray
        The integer positions of the tracks
        TODO: translate this to label space without computing
    """

    def apply_kernel_state_metric(
        pdf, previous_state_metric, previous_branches, kernel
    ):
        if isinstance(pdf, da.Array):
            return da.apply_gufunc(
                kernel_state_metric,
                "(x,y),(x,y),(x,y),(n,m)->(x,y),(x,y)",
                previous_state_metric,
                previous_branches,
                pdf,
                kernel,
                output_dtypes=[float, int],
            )
        else:
            return kernel_state_metric(
                previous_state_metric, previous_branches, pdf, kernel
            )

    def decode_most_probable_track(pdf, sigma, ocean_mask):
        kernel = gaussian_kernel(np.full(shape=(2,), fill_value=sigma))

        [pos0] = dask.compute(np.argmax(pdf[0, ...]))

        # all in log space
        state_metrics_ = [pdf[0, ...]]

        initial_branches = np.where(pdf[0, ...] != -np.inf, pos0, -1)
        branches_ = [initial_branches]

        for index in range(1, pdf.shape[0]):
            state_metric, positions = apply_kernel_state_metric(
                pdf[index, ...],
                state_metrics_[index - 1],
                branches_[index - 1],
                np.log(kernel),
            )

            state_metrics_.append(np.where(ocean_mask, state_metric, -np.inf))
            branches_.append(np.where(ocean_mask, positions, -1))

        state_metrics = np.stack(state_metrics_, axis=0)
        branches = np.stack(branches_, axis=0)

        reshaped_branches = branches.reshape(branches.shape[0], -1)

        most_likely_position = np.argmax(state_metrics[-1, ...])

        positions = [most_likely_position]
        for index in range(1, state_metrics.shape[0]):
            branch_index = reshaped_branches.shape[0] - index
            positions.append(reshaped_branches[branch_index, positions[index - 1]])

        return state_metrics, np.stack(positions[::-1])

    pdf = emission["pdf"].copy()
    pdf[{"time": 0}] = emission.initial

    state_metrics, positions = xr.apply_ufunc(
        decode_most_probable_track,
        np.log(pdf.fillna(0)),
        sigma,
        emission.mask,
        input_core_dims=[("x", "y"), (), ("x", "y")],
        output_core_dims=[("x", "y"), ()],
        dask="allowed",
    )

    coords = emission[["longitude", "latitude"]].stack(z=["x", "y"])
    track = coords.isel(z=positions, drop=True)

    return track.drop_vars(["cell_ids", "z", "x", "y"])


@numba.njit
def _propagate_timestep(M, kernel, emission, Tprevx, Tprevy):
    row, col = M.shape
    ks = kernel.shape[0]

    Mtemp = np.full((row, col), fill_value=-np.inf)
    Ttempx = np.full((row, col), fill_value=-1, dtype="int16")
    Ttempy = np.full((row, col), fill_value=-1, dtype="int16")

    for x in range(col):
        for y in range(row):
            if M[y, x] == -np.inf:
                continue

            kminlat = max(ks // 2 - y, 0)
            kmaxlat = min((ks - 1) - (y + ks // 2 - (row - 1)), ks - 1)
            kminlong = max(ks // 2 - x, 0)
            kmaxlong = min((ks - 1) - (x + ks // 2 - (col - 1)), ks - 1)

            mminlat = max(y - ks // 2, 0)
            mmaxlat = min(y + ks // 2, row - 1)
            mminlong = max(x - ks // 2, 0)
            mmaxlong = min(x + ks // 2, col - 1)

            B = (
                emission[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1]
                + kernel[kminlat : kmaxlat + 1, kminlong : kmaxlong + 1]
            )

            Msub = B + M[y, x]

            Mupdate = Mtemp[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1]
            Txupdate = Ttempx[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1]
            Tyupdate = Ttempy[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1]

            update = Msub > Mupdate

            Mtemp[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1] = np.where(
                update, Msub, Mupdate
            )
            Ttempx[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1] = np.where(
                update, x, Txupdate
            )
            Ttempy[mminlat : mmaxlat + 1, mminlong : mmaxlong + 1] = np.where(
                update, y, Tyupdate
            )

    return Mtemp, Ttempx, Ttempy


@numba.njit
def _reorder_track(Tprevx, Tprevy, Ttempx, Ttempy, index, M):
    row, col = M.shape

    Tx = np.full_like(Tprevx, fill_value=-1)
    Ty = np.full_like(Tprevy, fill_value=-1)

    for x in range(col):
        for y in range(row):
            if M[y, x] == -np.inf:
                continue

            Tx[y, x, :index] = Tprevx[Ttempy[y, x], Ttempx[y, x], :index]
            Ty[y, x, :index] = Tprevy[Ttempy[y, x], Ttempx[y, x], :index]
            Tx[y, x, index] = x
            Ty[y, x, index] = y

    return Tx, Ty


def _viterbi(emission, land_mask, sigma):
    kernel = np.log(gaussian_kernel(np.array([sigma, sigma]), type="discrete"))
    emission_ = np.log(emission)

    M = dask.compute(emission_[0, ...])[0]

    pos0 = np.argmax(M)
    y0, x0 = np.unravel_index(pos0, M.shape)

    Tprevx = np.full(M.shape + emission_.shape[:1], fill_value=-1, dtype="int16")
    Tprevx[y0, x0, 0] = x0
    Tprevy = np.full(M.shape + emission_.shape[:1], fill_value=-1, dtype="int16")
    Tprevy[y0, x0, 0] = y0

    for index in range(1, emission_.shape[0]):
        pdf = dask.compute(emission_[index, ...])[0]

        Mtemp, Ttempx, Ttempy = _propagate_timestep(M, kernel, pdf, Tprevx, Tprevy)
        Mtemp[land_mask] = -np.inf

        Tx, Ty = _reorder_track(Tprevx, Tprevy, Ttempx, Ttempy, index, Mtemp)

        M = Mtemp
        Tprevx = Tx
        Tprevy = Ty

    reshaped_M = np.reshape(M, -1)
    reshaped_x = np.reshape(Tprevx, (-1, emission.shape[0]))
    reshaped_y = np.reshape(Tprevy, (-1, emission.shape[0]))

    pos = np.argmax(reshaped_M)
    y, x = reshaped_y[pos, :], reshaped_x[pos, :]

    return y, x


def viterbi2(emission, sigma):
    pdf = emission["pdf"].copy()
    pdf[{"time": 0}] = emission.initial

    # different order for x and y, so we need to swap it
    x, y = xr.apply_ufunc(
        _viterbi,
        pdf.fillna(0),
        np.logical_not(emission.mask),  # ocean mask → land mask
        input_core_dims=[("x", "y"), ("x", "y")],
        output_core_dims=[(), ()],
        kwargs={"sigma": sigma},
        dask="allowed",
    )

    return (
        emission[["time", "latitude", "longitude"]].isel(x=x, y=y).drop_vars("cell_ids")
    )


### Healpix viterbi try ###


def _angular_distances(cell_ids, disk, level, ellipsoid="WGS84"):
    """
    Angular distances (radians) between each cell centre and its neighbourhood.

    Parameters
    ----------
    cell_ids : numpy.ndarray of uint64, shape (n,)
        Source cell indexes at depth `level`.
    disk : numpy.ndarray of int64, shape (n, M)
        Neighbourhood of each source cell, as returned by `kth_neighbourhood`.
        Entries equal to -1 are padding.
    level : int
        HEALPix depth of the cells.
    ellipsoid : str, default "WGS84"
        Reference ellipsoid.

    Returns
    -------
    numpy.ndarray of float, shape (n, M)
        Distances in radians, NaN where `disk` is padding.
    """
    valid = disk >= 0

    if ellipsoid == "sphere":
        return np.asarray(hgn.angular_distances(cell_ids, disk, level))

    # Ellipsoid case: geocentric angle between the centre vectors.
    # This is not the geodesic distance on the ellipsoid; the difference is
    # small but grows at high latitude.
    ids = np.where(valid, disk, 0).astype(np.uint64)

    # centre vectors of the sources, shape (n, 3)
    pc = np.stack(
        hgn.healpix_to_cartesian(cell_ids, level, ellipsoid=ellipsoid), axis=-1
    )
    # centre vectors of the neighbours, shape (n, M, 3)
    pd = np.stack(
        hgn.healpix_to_cartesian(ids.ravel(), level, ellipsoid=ellipsoid), axis=-1
    ).reshape(ids.shape + (3,))

    nc = np.linalg.norm(pc, axis=-1)  # (n,)
    nd = np.linalg.norm(pd, axis=-1)  # (n, M)
    dot = np.einsum("nmk,nk->nm", pd, pc)

    cosang = dot / (nd * nc[:, None])
    d = np.arccos(np.clip(cosang, -1.0, 1.0))

    return np.where(valid, d, np.nan)


def build_transitions(cell_ids, level, sigmas, truncate=4.0, ellipsoid="WGS84"):
    """
    Neighbours and log-transition weights for each sigma (radians).

    Pass the ellipsoid of the input cell IDs. For IDs from a legacy spherical
    grid, pass ``ellipsoid="sphere"``.

    Returns
    -------
    neighbors : tuple of numpy.ndarray of int, each shape (n, K_sigma)
        Local indices (0..n-1) of the predecessors j of each cell i.
        Padding entries point to i itself.
    logT : tuple of numpy.ndarray of float, each shape (n, K_sigma)
        log P(i | j) for j = neighbors[s, i, k].
        Padding entries are -inf.

    Notes
    -----
    Pull convention: for each destination i, we list its predecessors j.
    P(i | j) = exp(w(i, j)) / Z_j, where Z_j sums over the whole disk of j,
    including cells outside the domain. This matches the normalisation used
    by Gaussian1DHealpix, where mass leaving the domain is not renormalised.
    """
    if ellipsoid is None:
        ellipsoid = "WGS84"

    cell_ids = np.asarray(cell_ids, dtype=np.uint64)
    n = cell_ids.size

    # sorted lookup table, to map a HEALPix index to a local index
    order = np.argsort(cell_ids)
    sorted_ids = cell_ids[order]

    # approximate cell size (radians), used to choose the number of rings
    pix_size = np.sqrt(np.pi / 3) / (2**level)

    all_nbr, all_logT = [], []

    for sigma in np.atleast_1d(np.asarray(sigmas, dtype=float)):
        radius = truncate * sigma
        # kth_neighbourhood(ring=k) returns the full disk of radius k cells
        rings = int(np.ceil(radius / pix_size)) + 1

        # full disk around each cell, shape (n, M), -1 is padding
        disk = np.asarray(
            hgn.kth_neighbourhood(cell_ids, level, rings, num_threads=0),
            dtype=np.int64,
        )
        valid_hp = disk >= 0

        # angular distances, NaN on padding
        d = _angular_distances(cell_ids, disk, level, ellipsoid=ellipsoid)

        # Gaussian log-weights, -inf outside the radius and on padding
        inside = valid_hp & np.isfinite(d) & (d <= radius)
        w = np.where(inside, -(np.nan_to_num(d) ** 2) / (2.0 * sigma**2), -np.inf)

        # normalisation over the whole disk of each source (outside cells included)
        logZ = logsumexp(w, axis=1)  # (n,)

        # padding replaced by 0 so that searchsorted never sees -1
        ids = np.where(valid_hp, disk, 0).astype(np.uint64)

        # keep only neighbours that belong to the domain, and map them to local indices
        pos = np.searchsorted(sorted_ids, ids.ravel()).reshape(ids.shape)
        pos = np.clip(pos, 0, n - 1)
        in_dom = (sorted_ids[pos] == ids) & np.isfinite(w)
        loc = order[pos]

        # compact each row so the valid entries come first
        perm = np.argsort(~in_dom, axis=1, kind="stable")
        in_dom_s = np.take_along_axis(in_dom, perm, axis=1)
        w_s = np.take_along_axis(w, perm, axis=1)
        loc_s = np.take_along_axis(loc, perm, axis=1)

        # trim to the maximum number of valid neighbours
        K = max(int(in_dom.sum(axis=1).max()), 1)
        print(
            f"sigma={sigma:.4g} rad | rings={rings} | "
            f"M(candidats)={disk.shape[1]} | K(valides)={K} | "
            f"taille table ~{n * K * (4 + 4) / 1e6:.0f} Mo"
        )
        in_dom_s, w_s, loc_s = in_dom_s[:, :K], w_s[:, :K], loc_s[:, :K]

        nbr = np.where(in_dom_s, loc_s, np.arange(n)[:, None])
        logT = np.where(in_dom_s, w_s - logZ[nbr], -np.inf)
        all_nbr.append(nbr.astype(np.int32))
        all_logT.append(logT.astype(np.float32))

    # Each sigma has a different support radius and hence a different row width.
    # Keep its sparse table intact: stacking requires equal widths and padding
    # everything to the widest table wastes memory without changing the model.
    return tuple(all_nbr), tuple(all_logT)


def _grid_ellipsoid(emission):
    """Ellipsoid of the HEALPix grid of ``emission`` (``"sphere"`` if not recorded)."""
    try:
        ellipsoid = getattr(emission.dggs.grid_info, "ellipsoid", None)
    except ValueError:
        # no DGGS index on the dataset
        ellipsoid = None
    if ellipsoid is None:
        ellipsoid = emission["cell_ids"].attrs.get("ellipsoid")
    if ellipsoid is None:
        return "sphere"
    return ellipsoid


def viterbi_healpix(emission, sigmas, truncate=4.0, ellipsoid=None, level=None):
    """
    Viterbi decoding on a HEALPix grid, with a sigma that may change per time step.

    Parameters
    ----------
    emission : xarray.Dataset
        Dimensions (time, cells) for 'pdf'; 'initial' on cells;
        'mask' on cells (True = ocean); 'predictor_index' on time
        (index into `sigmas`; as in the HMM filter, the transition from
        step ``t`` to step ``t + 1`` uses the index of step ``t``, so the
        index of the last step is not used); and 'cell_ids'.
    sigmas : sequence of float
        Standard deviations in radians.
    truncate : float, default 4.0
        Truncation radius in units of sigma.
    ellipsoid : ellipsoid-like, optional
        Reference ellipsoid of the HEALPix grid. By default, the ellipsoid
        recorded with the grid of ``emission`` (``"sphere"`` if there is none):
        the cell ids only give the right positions on the ellipsoid they were
        computed for.

    Returns
    -------
    xarray.Dataset
        Most probable track, with 'cell_ids', 'longitude' and 'latitude' on time.
    """
    if ellipsoid is None:
        ellipsoid = _grid_ellipsoid(emission)
    if level is None:
        level = emission.dggs.grid_info.level

    sigmas = np.atleast_1d(np.asarray(sigmas, dtype=float))
    cell_ids = np.asarray(emission["cell_ids"].values, dtype=np.uint64)

    pdf = emission["pdf"].transpose("time", "cells").values
    initial = emission["initial"].transpose("cells").values
    ocean = np.asarray(emission["mask"].transpose("cells").values, dtype=bool)
    predictor_index = np.asarray(emission["predictor_index"].values, dtype=int)

    T, n = pdf.shape
    print(f"T={T},n={n}")
    # validate every index, including the last one that no transition uses
    if np.any((predictor_index < 0) | (predictor_index >= len(sigmas))):
        raise ValueError("predictor_index is out of range of the sigma list")
    # the transition t - 1 -> t uses the index of step t - 1
    sig_idx = predictor_index[:-1]

    # emissions in log space; the first step uses the initial distribution
    with np.errstate(divide="ignore"):
        logE = np.log(np.nan_to_num(pdf, nan=0.0))
        logE[0] = np.log(np.nan_to_num(initial, nan=0.0))
    print("début neighbors")
    # sigmas arrondis pour éviter les doublons dus au flottant
    sigmas_r = np.array([float(f"{s:.10g}") for s in sigmas])

    # Only build tables for sigmas used by outgoing transitions.
    unique_vals, sig_idx_u = np.unique(sigmas_r[sig_idx], return_inverse=True)
    print(f"nombre de sigmas demandés : {len(sigmas)}")
    print(f"sigmas uniques utilisés   : {len(unique_vals)}")
    print(f"valeurs                   : {unique_vals}")
    print(
        f"transitions par sigma    : {np.bincount(sig_idx_u, minlength=len(unique_vals))}"
    )
    print(f"n={n}, T={T}, level={level}")
    neighbors, logT = build_transitions(
        cell_ids, level, unique_vals, truncate=truncate, ellipsoid=ellipsoid
    )
    print("fin neighbors")
    rows = np.arange(n)
    # float64 like the work buffers: np.take(..., out=buf) refuses to cast
    M = np.where(ocean, logE[0], -np.inf).astype(np.float64, copy=False)
    back = np.zeros((T, n), dtype=np.int32)

    bufs = [np.empty(nb.shape, dtype=np.float64) for nb in neighbors]

    for t in range(1, T):
        # same convention as hmm.filter: the transition t - 1 -> t uses the
        # index of the step it starts from
        s = sig_idx_u[t - 1]
        nbr, lt, buf = neighbors[s], logT[s], bufs[s]

        np.take(M, nbr, out=buf, mode="clip")  # buf = M[nbr], sans allocation
        buf += lt  # buf = M[nbr] + logT, en place

        k = buf.argmax(axis=1)
        back[t] = nbr[rows, k]
        best = buf[rows, k]
        M = np.where(ocean, best + logE[t], -np.inf)

    if not np.isfinite(M).any():
        raise ValueError("no feasible path: all final scores are zero")

    # backtracking
    path = np.empty(T, dtype=np.int64)
    path[-1] = np.argmax(M)
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]

    cell_path = cell_ids[path]
    lon, lat = hgn.healpix_to_lonlat(cell_path, level, ellipsoid=ellipsoid)

    return xr.Dataset(
        {
            "cell_ids": ("time", cell_path),
            "longitude": ("time", np.asarray(lon)),
            "latitude": ("time", np.asarray(lat)),
        },
        coords={"time": emission["time"].values},
    )
import numpy as np
import scipy.sparse as sp
import xarray as xr
import healpix_geo.nested as hgn

def get_neighbours(cell_ids, level):
    """
    Retourne un tableau (N, 8) d'indices dans cell_ids.
    -1 si le voisin n'est pas dans cell_ids (terre ou hors bbox).
    """
    cell_ids = np.asarray(cell_ids, dtype=np.uint64)

    # kth_neighbourhood renvoie [centre, 8 voisins] : on retire le centre
    nb_ids = hgn.kth_neighbourhood(cell_ids, level, 1, num_threads=0)[:, 1:]

    order = np.argsort(cell_ids)
    sorted_ids = cell_ids[order]

    pos = np.searchsorted(sorted_ids, nb_ids)
    pos = np.clip(pos, 0, len(sorted_ids) - 1)
    found = sorted_ids[pos] == nb_ids

    return np.where(found, order[pos], -1).astype(np.int64)


def kappa_steps(sigma, level, c=6.0):
    """
    Number of sub-steps and per-neighbour weight for a Gaussian of std `sigma`.

    Same parametrisation as DiffusionHealpix: variance per sub-step is c * kappa,
    with kappa <= 1/8 and a 20 % safety margin on n.
    """
    pix = np.sqrt(4 * np.pi / (12 * (2**level) ** 2))
    s_cell = sigma / pix  # sigma in cell units
    n = max(1, int(np.ceil(1.2 * 8 * s_cell**2 / c)))
    kappa = s_cell**2 / (n * c)
    return kappa, n


def predecessor_table(cell_ids, level, kappa):
    """
    One diffusion sub-step (flux-free, water cells only).

    For each water cell i, returns its 9 candidate predecessors: itself and its
    8 water neighbours, with log-weights. Land neighbours are absent, so mass
    stays in place at the coast. M is symmetric: predecessors equal neighbours.
    Padding entries point to i itself with weight -inf.
    """
    nb = get_neighbours(cell_ids, level)  # (N, 8), -1 for land or outside domain
    N = nb.shape[0]
    self_idx = np.arange(N)[:, None]
    valid = nb >= 0
    deg = valid.sum(axis=1)

    P9 = np.hstack([self_idx, np.where(valid, nb, self_idx)])
    with np.errstate(divide="ignore"):
        L9 = np.hstack([
            np.log(1.0 - kappa * deg)[:, None],  # self: mass not sent to water neighbours
            np.where(valid, np.log(kappa), -np.inf),
        ])
    return P9, L9

def adaptive_edges(cell_ids, level, sigma, max_rowsum=0.5, safety=1.2, ellipsoid="sphere"):
    """
    Edge weights from the true distance between neighbouring cells:
    K_ij = alpha * exp(-d_ij² / (2 sigma²)), with alpha chosen so that the
    per-axis variance after n sub-steps equals sigma².
    Returns neighbours (N, 8), water mask (N, 8), edge weights K (N, 8) and n.
    """
    cell_ids = np.asarray(cell_ids, dtype=np.uint64)

    nb = get_neighbours(cell_ids, level)  # (N, 8), -1 outside the domain
    valid = nb >= 0
    interior = valid.all(axis=1)

    # neighbour identifiers without the centre, same order as get_neighbours
    ring = hgn.kth_neighbourhood(cell_ids, level, 1, num_threads=0)[:, 1:]
    d = _angular_distances(cell_ids, ring, level, ellipsoid=ellipsoid)  # (N, 8), rad
    d = np.nan_to_num(d)

    #g = np.where(valid, np.exp(-(d**2) / (2 * sigma**2)), 0.0)
    g = np.exp(-(d**2) / (2 * sigma**2))
    # mean over interior cells of sum_j g_ij d_ij²
    S = np.where(valid, g * d**2, 0.0).sum(axis=1)[interior].mean()

    alpha1 = 2 * sigma**2 / S             # scale for n = 1
    rowsum1 = alpha1 * g.sum(axis=1)
    n = max(1, int(np.ceil(safety * rowsum1.max() / max_rowsum)))

    # K = (alpha1 / n) * g
    K = np.where(valid, (alpha1 / n) * g, 0.0)
    diag = 1.0 - (alpha1 / n) * g.sum(axis=1)
    print(f"sigma={sigma:.4g} | n={n} | max rowsum={K.sum(axis=1).max():.3f}")

    return nb, valid, K, n , diag


def predecessor_table_adaptive(nb, valid, K, diag):
    """
    Predecessor table (N, 9): the cell itself, then its 8 water neighbours,
    with log-weights. The self-weight is the complement 1 - row sum.
    """
    N = nb.shape[0]
    self_idx = np.arange(N)[:, None]
    # rowsum = K.sum(axis=1)
    rowsum = 1.0 - diag
    if rowsum.max() > 1:
        raise ValueError("row sum > 1: negative diagonal, increase n")

    P9 = np.hstack([self_idx, np.where(valid, nb, self_idx)])
    with np.errstate(divide="ignore"):
        L9 = np.hstack([
            np.log(1.0 - rowsum)[:, None],
            # np.full((N, 1), -np.inf),
            np.where(valid, np.log(K), -np.inf),
            # np.where(valid, np.log(K / K.sum(axis=1, keepdims=True)), -np.inf),
        ])
    return P9, L9

def sparse_from_table(P9, L9):
    """Sparse N x N matrix M built from the predecessor table (weights = exp(L9))."""
    N, K = P9.shape
    m = np.isfinite(L9).ravel()
    rows = np.repeat(np.arange(N), K)[m]
    cols = P9.ravel()[m]
    vals = np.exp(L9.ravel()[m])
    return sp.csr_matrix((vals, (rows, cols)), shape=(N, N))

def transition_table(M, n, eps):
    """
    Multi-step transition A = M^n, pruned and column-normalised.

    Entries below `eps` are set to zero at each power to keep A sparse.
    Columns are renormalised so that each source keeps unit mass on water.
    Returns, for each destination i, its K predecessors j with A[i, j] > 0,
    as arrays of shape (N, K) and log-weights (padding: -inf).
    """
    A = sp.identity(M.shape[0], format="csr")
    for _ in range(n):
        A = (M @ A).tocsr()
        A.data[A.data < eps] = 0.0  # prune: drop negligible probabilities
        A.eliminate_zeros()

    colsum = np.asarray(A.sum(axis=0)).ravel()
    # A = (A @ sp.diags(1.0 / np.maximum(colsum, 1e-300))).tocsr()

    N = A.shape[0]
    lens = np.diff(A.indptr)
    K = max(int(lens.max()), 1)  # widest row, used as padded width
    rows = np.repeat(np.arange(N), lens)
    k = np.arange(A.nnz) - A.indptr[rows]

    pred = np.tile(np.arange(N)[:, None], (1, K))  # padding: self
    logA = np.full((N, K), -np.inf)
    pred[rows, k] = A.indices
    with np.errstate(divide="ignore"):
        logA[rows, k] = np.log(A.data)
    return pred, logA

# def bridge(start, end, P9, L9, n):
#     """
#     Most probable path from `start` to `end` in exactly `n` sub-steps.

#     Viterbi on M without emission: the bridge is pinned at both ends, so the
#     intermediate cells are chosen by max-product only. Returns n + 1 indices,
#     from `start` to `end`. Raises if no path of length n exists.
#     """
#     N = P9.shape[0]
#     rows = np.arange(N)
#     score = np.full(N, -np.inf)
#     score[start] = 0.0
#     back = np.zeros((n, N), dtype=np.uint8)  # index in 0..8 into the 9 candidates

#     for s in range(n):
#         cand = score[P9] + L9
#         k = np.argmax(cand, axis=1)
#         back[s] = k
#         score = cand[rows, k]

#     if not np.isfinite(score[end]):
#         raise ValueError(f"no bridge from {start} to {end} in {n} sub-steps")

#     path = [end]
#     cur = end
#     for s in range(n - 1, -1, -1):
#         cur = P9[cur, back[s, cur]]
#         path.append(cur)
#     return path[::-1]

def bridge_marginal(start, end, P9, L9, n):
    """
    Most probable position at each sub-step, given start and end, via
    forward-backward (sum-product) on M without emission.

    Returns n + 1 indices, from `start` to `end`. The first and last entries
    are forced to `start` and `end`.
    """
    N = P9.shape[0]
    W = np.exp(L9)  # transition weights, (N, 9), 0 for padding

    # forward: alpha[s] = P(at cell i at sub-step s | start)
    alpha = np.zeros((n + 1, N))
    alpha[0, start] = 1.0
    for s in range(n):
        a = alpha[s][P9] * W          # (N, 9)
        tot = a.sum(axis=1)
        alpha[s + 1] = tot
        alpha[s + 1] /= max(alpha[s + 1].sum(), 1e-300)  # scale to avoid underflow

    if alpha[n, end] <= 0:
        raise ValueError(f"no bridge from {start} to {end} in {n} sub-steps")

    # backward: beta[s] = P(reach end from cell i at sub-step s)
    beta = np.zeros((n + 1, N))
    beta[n, end] = 1.0
    for s in range(n - 1, -1, -1):
        b = W * beta[s + 1][P9]       # (N, 9)
        beta[s] = b.sum(axis=1)
        beta[s] /= max(beta[s].max(), 1e-300)

    # marginal: gamma[s] ∝ alpha[s] * beta[s]
    gamma = alpha * beta
    path = np.argmax(gamma, axis=1)
    path[0], path[-1] = start, end
    return list(path)


def viterbi_diffusion(emission, sigmas, c=6.0, eps=1e-12, level=None, ellipsoid=None):
    """
    Viterbi decoding with flux-free diffusion transitions on water cells.

    Two stages:
      1. Coarse Viterbi, one step per day, with A = M^n (multi-step diffusion,
         pruned at `eps`) and the daily emission.
      2. Bridges between consecutive days, Viterbi on M over n sub-steps with
         no emission, pinned at the coarse positions.

    Parameters
    ----------
    emission : xarray.Dataset
        'pdf' (time, cells), 'initial' (cells), 'mask' (cells, True = water),
        'predictor_index' (time), 'cell_ids'.
    sigmas : sequence of float
        Standard deviations in radians, indexed by 'predictor_index'.
    c : float, default 6.0
        Variance per unit kappa per sub-step, from the diffusion calibration.
    eps : float, default 1e-8
        Pruning threshold for the multi-step transition A = M^n.

    Returns
    -------
    xarray.Dataset
        Track on sub-steps ('cell_ids', 'longitude', 'latitude'), with
        'day_substep' giving the index of each day in that sequence.
    """
    if level is None:
        level = emission.dggs.grid_info.level
    if ellipsoid is None:
        ellipsoid = emission.dggs.grid_info.ellipsoid
    sigmas = np.atleast_1d(np.asarray(sigmas, dtype=float))
    cell_ids_all = np.asarray(emission["cell_ids"].values, dtype=np.uint64)
    ocean = np.asarray(emission["mask"].transpose("cells").values, dtype=bool)
    water = np.where(ocean)[0]  # restrict everything to water cells
    cell_ids = cell_ids_all[water]
    N = cell_ids.size

    pdf = emission["pdf"].transpose("time", "cells").values[:, water]
    initial = emission["initial"].transpose("cells").values[water]
    sig_idx = np.asarray(emission["predictor_index"].values, dtype=int)
    T = pdf.shape[0]
    print(f"[init] T={T} jours, N={N} cellules d'eau, sigmas={sigmas}")
    print(f"[init] sig_idx uniques={np.unique(sig_idx)}")

    # log-emissions; the first day uses the initial distribution
    with np.errstate(divide="ignore"):
        logE = np.log(np.nan_to_num(pdf, nan=0.0))
        logE[0] = np.log(np.nan_to_num(initial, nan=0.0))
    print(f"[init] logE[0] fini={np.isfinite(logE[0]).sum()}/{N}")
    # one transition table per sigma actually used
    cache = {}
    # for s in np.unique(sig_idx):
    #     kappa, n = kappa_steps(sigmas[s], level, c)
    #     P9, L9 = predecessor_table(cell_ids, level, kappa)
    #     M = sparse_from_table(P9, L9)
    #     pred, logA = transition_table(M, n, eps)
    #     print(f"[table] sigma={sigmas[s]:.4g} n={n} "
    #       f"K={pred.shape[1]} nnz_moyen={np.mean(np.isfinite(logA).sum(axis=1)):.1f}")
    #     cache[s] = dict(n=n, P9=P9, L9=L9, pred=pred, logA=logA)
    #     print(f"sigma={sigmas[s]:.4g} | kappa={kappa:.3e} | n={n} | K={pred.shape[1]}")
    for s in np.unique(sig_idx):
        # nb, valid, K, n = adaptive_edges(cell_ids, level, sigmas[s],ellipsoid=ellipsoid)
        nb, valid, K, n, diag = adaptive_edges(cell_ids, level, sigmas[s], ellipsoid=ellipsoid)
        P9, L9 = predecessor_table_adaptive(nb, valid, K, diag)
        M = sparse_from_table(P9, L9)
        # M = (M @ sp.diags(1.0 / np.maximum(np.asarray(M.sum(axis=0)).ravel(), 1e-300))).tocsr()
        pred, logA = transition_table(M, n, eps)
        cache[s] = dict(n=n, P9=P9, L9=L9, pred=pred, logA=logA)
        print(f"sigma={sigmas[s]:.4g} | n={n} | K={pred.shape[1]}")
    # Stage 1: coarse Viterbi, one step per day on A = M^n
    rows = np.arange(N)
    delta = logE[0].copy()    
    deltas = np.full((T, N), -np.inf)
    deltas[0] = delta
    back = np.zeros((T, N), dtype=np.int32)
    for t in range(1, T):
        cc = cache[sig_idx[t]]
        cand = delta[cc["pred"]] + cc["logA"]
        k = np.argmax(cand, axis=1)
        back[t] = cc["pred"][rows, k]
        # deltas[t] = delta
        delta = cand[rows, k] + logE[t]
        # from scipy.special import logsumexp
        # delta = logsumexp(cand, axis=1) + logE[t]
        deltas[t] = delta

        if t % 10 == 0:
            print(f"[coarse] t={t}/{T} | max delta={np.max(delta[np.isfinite(delta)]):.2f} "
              f"| cellules finies={np.isfinite(delta).sum()}/{N}")
    deltas[T - 1] = delta
    if not np.isfinite(delta).any():
        raise ValueError("no feasible path: all final scores are zero")

    x = np.empty(T, dtype=np.int64)
    x[-1] = np.argmax(delta)
    for t in range(T - 1, 0, -1):
        x[t - 1] = back[t, x[t]]
    print(f"[coarse] terminé | positions x[0..4]={x[:5]} | x[-1]={x[-1]}")
    # # Stage 2: bridges between consecutive coarse positions, on M
    # full = [x[0]]
    # day_pos = [0]
    # for t in range(1, T):
    #     cc = cache[sig_idx[t]]
    #     # seg = bridge(x[t - 1], x[t], cc["P9"], cc["L9"], cc["n"])
    #     seg = bridge_marginal(x[t - 1], x[t], cc["P9"], cc["L9"], cc["n"])
    #     full.extend(seg[1:])  # drop the start point, already in `full`
    #     day_pos.append(len(full) - 1)
    #     if t % 10 == 0:
    #         print(f"[bridge] t={t}/{T} | n={cc['n']} | sous-pas cumulés={len(full)}")
    # sub_idx = np.asarray(full, dtype=np.int64)
    # cells = cell_ids[sub_idx]
    # lon, lat = hgn.healpix_to_lonlat(cells, level, ellipsoid="sphere")

    # # Linear interpolation of timestamps between consecutive days, so that
    # # every sub-step gets a datetime and the output has a single dimension.
    # days = np.asarray(emission["time"].values).astype("datetime64[s]")
    # day_seconds = days.astype(np.int64)
    # sub_seconds = np.interp(np.arange(len(full)), day_pos, day_seconds)
    # sub_time = sub_seconds.astype(np.int64).astype("datetime64[s]")

    # # Mark the coarse daily positions (the Viterbi nodes, not the bridge nodes)
    # is_day = np.zeros(len(full), dtype=bool)
    # is_day[day_pos] = True

    # return xr.Dataset(
    #     {
    #         "cell_ids": ("time", cells),
    #         "longitude": ("time", np.asarray(lon)),
    #         "latitude": ("time", np.asarray(lat)),
    #         "is_day": ("time", is_day),
    #     },
    #     coords={"time": sub_time},
    # )
        # Stage 2 désactivée : on ne garde que les positions journalières
    cells = cell_ids[x]  # x indexe déjà les cellules d'eau
    cells_path = cell_ids[x]
    lon, lat = hgn.healpix_to_lonlat(cells, level, ellipsoid=ellipsoid)
    d = _angular_distances(
        cells_path[:-1].astype(np.int64),
        cells_path[1:, None].astype(np.int64),
        level,
        ellipsoid=ellipsoid,
    )[:, 0]
    sigma0 = sigmas[0]
    print(f"[dist] sigma={sigma0:.4g} rad ({np.degrees(sigma0):.3f} deg), 3 sigma={3 * sigma0:.4g} rad")
    print(f"[dist] max={np.nanmax(d):.4g} rad, médiane={np.nanmedian(d):.4g} rad")
    print(f"[dist] max d/sigma={np.nanmax(d) / sigma0:.2f}")
    print(f"[dist] pas > 3 sigma : {np.sum(d > 3 * sigma0)}/{d.size}")
    print(f"[dist] indices des sauts > 3 sigma : {np.where(d > 3 * sigma0)[0][:20]}")
    print(ellipsoid)
    result = xr.Dataset(
        {
            "cell_ids": ("time", cells),
            "longitude": ("time", np.asarray(lon)),
            "latitude": ("time", np.asarray(lat)),
            "is_day": ("time", np.ones(T, dtype=bool)),
        },
        coords={"time": emission["time"].values},
    )
    np.savez("viterbi_deltas_prod.npz", deltas=deltas, cell_ids=cell_ids)
    result.to_zarr("viterbi_diffusion.zarr",     
                    mode="w",
                    consolidated=True,
                    storage_options=None,
                    zarr_format=2,)
    return result

import numpy as np
import healpix_geo.nested as hpg_n


def measure_spread(predict, cell_ids, level, ellipsoid="sphere",
                   centre_index=None, n_directions=16,
                   threshold=1e-6, sigma_requested=None):
    cell_ids = np.asarray(cell_ids)
    n = len(cell_ids)
    c = n // 2 if centre_index is None else int(centre_index)

    # 1. Dirac au centre
    x = np.zeros(n, dtype=np.float32)
    x[c] = 1.0

    # 2. Convolution
    resp = np.clip(np.asarray(predict(x)).ravel(), 0.0, None)

    # 3. Nettoyage, avec suivi de la masse retirée
    mass_total = float(resp.sum())
    small = resp < threshold * resp.max()
    mass_removed = float(resp[small].sum())
    resp[small] = 0.0

    # 4. Positions dans un repère local centré sur la source
    lon, lat = hpg_n.healpix_to_lonlat(cell_ids, level, ellipsoid=ellipsoid)
    lo, la = np.radians(lon), np.radians(lat)
    lo_c, la_c = lo[c], la[c]
    dlo = lo - lo_c
    cosc = np.sin(la_c) * np.sin(la) + np.cos(la_c) * np.cos(la) * np.cos(dlo)
    sel = (resp > 0) & (cosc > 0)
    w = resp[sel] / resp[sel].sum()
    xs = np.cos(la[sel]) * np.sin(dlo[sel]) / cosc[sel]
    ys = (np.cos(la_c) * np.sin(la[sel])
          - np.sin(la_c) * np.cos(la[sel]) * np.cos(dlo[sel])) / cosc[sel]
    xs -= np.sum(w * xs)
    ys -= np.sum(w * ys)

    # 5. Écart-type par direction
    thetas = np.linspace(0, np.pi, n_directions, endpoint=False)
    var = np.array([np.sum(w * (xs * np.cos(t) + ys * np.sin(t)) ** 2)
                    for t in thetas])
    sig_dir = np.sqrt(var)

    # 6. Résumé
    sigma_real = float(np.sqrt(var.mean()))
    out = {
        "sigma_directions": sig_dir,
        "isotropy_index": float(sig_dir.max() / sig_dir.min()),
        "sigma_real": sigma_real,          # radians
        "mass_total": mass_total,
        "mass_removed": mass_removed,      # à regarder : doit être négligeable
    }
    if sigma_requested is not None:
        out["sigma_requested"] = sigma_requested
        out["ratio"] = sigma_real / sigma_requested
    return out