"""Movement on a mixed-level grid: the kernel cache, the predictor and the factory.

The fixture is a block of level-7 leaves around a point: an inner 3 x 3 block, a
wall of blocked (land) leaves around it, and an outer ring of sea. The two innermost
leaves of the block are refined one level, the "river". With a gap in the wall the
river opens to the sea through one leaf; without it the inner block is closed.
Everything is built with public ``healpix_geo`` calls; the expected adjacency is
computed in the tests from ``healpix_geo.nested.neighbours``, not from the code
under test.
"""

import warnings
from collections import Counter

import healpix_analyse
import healpix_geo.nested
import numpy as np
import pytest
import xarray as xr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from pangeo_fish import helpers
from pangeo_fish.hmm.mixed import MixedWaterKernels
from pangeo_fish.hmm.prediction import GaussianMixedHealpixAnalyse
from pangeo_fish.mixed import read_leaf_set

LEVEL = 7
SIGMA_KM = 40.0  # about 0.8 leaf at level 7, so the kernel reaches across the wall


def _rings():
    centre = np.asarray(
        healpix_geo.nested.lonlat_to_healpix(
            np.array([10.0]), np.array([45.0]), LEVEL, ellipsoid="WGS84"
        ),
        dtype="uint64",
    )
    rings = [{int(centre[0])}]
    seen = set(rings[0])
    for _ in range(3):
        ids = np.array(sorted(rings[-1]), dtype="uint64")
        around = np.asarray(healpix_geo.nested.neighbours(ids, LEVEL)).ravel()
        new = {int(v) for v in around if v >= 0} - seen
        seen |= new
        rings.append(new)
    return rings


def make_ds(*, gap=True, river=True, wet=False, ellipsoid="WGS84"):
    rings = _rings()
    assert [len(r) for r in rings] == [1, 8, 16, 24]
    centre = next(iter(rings[0]))
    mouth = min(rings[1])  # the inner leaf next to the gap

    def around(cell):
        ids = np.array([cell], dtype="uint64")
        return {
            int(v)
            for v in np.asarray(healpix_geo.nested.neighbours(ids, LEVEL)).ravel()
            if v >= 0
        }

    # the gap shares an edge with the mouth: of two touching leaves, an edge pair has
    # more common neighbours than a corner pair
    gap_leaf = max(
        sorted(around(mouth) & rings[2]),
        key=lambda cell: len(around(cell) & around(mouth)),
    )
    refined = {centre, mouth} if river else set()
    wall = rings[2] - ({gap_leaf} if gap else set())

    levels, ids, blocked, fine = [], [], [], []
    for cell in sorted(set().union(*rings)):
        if cell in refined:
            for child in range(4):
                levels.append(LEVEL + 1)
                ids.append(4 * cell + child)
                blocked.append(False)
                fine.append(True)
        else:
            levels.append(LEVEL)
            ids.append(cell)
            blocked.append(cell in wall)
            fine.append(False)
    zuniq = healpix_geo.nested.to_zuniq(
        np.array(ids, dtype="uint64"), np.array(levels, dtype="uint8")
    )
    order = np.argsort(zuniq)
    ds = xr.Dataset(
        coords={"zuniq": ("cells", zuniq[order], {"ellipsoid": ellipsoid})},
    )
    ds["mask"] = ("cells", ~np.array(blocked)[order])
    if wet:
        ds["wet_fraction"] = ("cells", np.where(np.array(fine)[order], 0.5, 1.0))
    return ds


def touching_pairs(leaves):
    """Positions ``(first, second)`` of the pairs of leaves that touch, both ways.

    From the NESTED neighbours at the finer leaf's level: the neighbour is the
    other leaf, or its child, or its parent.
    """
    index = {
        (int(lv), int(i)): k for k, (lv, i) in enumerate(zip(leaves.levels, leaves.ids))
    }
    first, second = [], []
    for k, (lv, i) in enumerate(zip(leaves.levels, leaves.ids)):
        around = healpix_geo.nested.neighbours(np.array([i], dtype="uint64"), int(lv))
        for n in np.asarray(around).ravel():
            if n < 0:
                continue
            other = index.get((int(lv), int(n)))
            if other is None:
                other = index.get((int(lv) - 1, int(n) // 4))
            if other is not None and other != k:
                first.append(k)
                second.append(other)
    pairs = {(a, b) for a, b in zip(first, second)} | {
        (b, a) for a, b in zip(first, second)
    }
    pairs = np.array(sorted(pairs))
    return pairs[:, 0], pairs[:, 1]


def dense(operator):
    row_offsets, columns, weights, n_columns = operator
    return csr_matrix(
        (weights, columns, row_offsets), shape=(len(row_offsets) - 1, n_columns)
    ).toarray()


def state(leaves, seed=0):
    x = np.random.default_rng(seed).random(len(leaves))
    x[leaves.blocked] = 0.0
    return x / x.sum()


@pytest.fixture(scope="module")
def leaves():
    return read_leaf_set(make_ds())


@pytest.fixture(scope="module")
def kernels(leaves):
    return MixedWaterKernels(leaves)


class Spy:
    """Count the calls of the library functions that build or transpose operators."""

    NAMES = (
        "multiorder_filter_operator",
        "multiorder_water_distances",
        "multiorder_filter_operator_from_distances",
        "transpose_filter_operator",
    )

    def __init__(self, monkeypatch):
        self.calls = Counter()
        for name in self.NAMES:
            original = getattr(healpix_analyse, name)

            def wrapper(*args, _original=original, _name=name, **kwargs):
                self.calls[_name] += 1
                return _original(*args, **kwargs)

            monkeypatch.setattr(healpix_analyse, name, wrapper)


def test_closed_wall_lets_no_weight_across(kernels, leaves):
    """Fails if the blocked leaves do not reach the library (nothing else cuts the wall)."""
    closed = MixedWaterKernels(read_leaf_set(make_ds(gap=False)))
    closed_leaves = closed.leaf_set
    first, second = touching_pairs(closed_leaves)
    free = ~closed_leaves.blocked
    keep = free[first] & free[second]
    adjacency = csr_matrix(
        (np.ones(keep.sum()), (first[keep], second[keep])),
        shape=(len(closed_leaves),) * 2,
    )
    _, label = connected_components(adjacency, directed=False)
    inside = free & np.isin(
        closed_leaves.zuniq, closed_leaves.zuniq[free][label[free] == label[free][0]]
    )
    # the river and the sea are different geometric components once the wall is closed
    assert 0 < inside.sum() < free.sum()
    matrix = dense(closed.operator(SIGMA_KM))
    across = matrix[np.ix_(inside, free & ~inside)]
    assert across.shape[0] > 0 and across.shape[1] > 0
    assert not across.any()
    assert not matrix[np.ix_(free & ~inside, inside)].any()
    assert matrix[np.ix_(inside, inside)].sum() > 0


def test_river_reaches_the_sea_only_through_the_gap(leaves):
    """Fails if the contact pairs are not passed on, or the gap leaf is blocked."""
    rings = _rings()
    position = {int(z): k for k, z in enumerate(leaves.zuniq)}

    def at_level(cells):
        z = healpix_geo.nested.to_zuniq(
            np.array(sorted(cells), dtype="uint64"), np.full(len(cells), LEVEL, "uint8")
        )
        return np.array([position[int(v)] for v in z])

    river = np.flatnonzero(leaves.levels == LEVEL + 1)
    outer = at_level(rings[3])
    gap = np.flatnonzero(
        ~leaves.blocked & np.isin(np.arange(len(leaves)), at_level(rings[2]))
    )
    assert gap.size == 1

    open_gap = dense(MixedWaterKernels(leaves).operator(60.0))
    assert open_gap[np.ix_(outer, river)].sum() > 0

    # the same leaves, listing every touching pair except those of the gap leaf with the sea
    first, second = touching_pairs(leaves)
    free = ~leaves.blocked
    sea_edge = (np.isin(first, gap) & np.isin(second, outer)) | (
        np.isin(second, gap) & np.isin(first, outer)
    )
    assert sea_edge.any()
    listed = free[first] & free[second] & ~sea_edge
    ds = make_ds()
    ds["water_contact_from"] = ("water_contacts", leaves.zuniq[first[listed]])
    ds["water_contact_to"] = ("water_contacts", leaves.zuniq[second[listed]])
    closed = dense(MixedWaterKernels(read_leaf_set(ds)).operator(60.0))
    assert closed[np.ix_(outer, river)].sum() == 0
    assert closed[np.ix_(river, river)].sum() > 0


def test_forward_conserves_mass(kernels, leaves):
    """Fails if the weights are not normalised per source, or land takes part."""
    matrix = dense(kernels.operator(SIGMA_KM))
    free = ~leaves.blocked
    np.testing.assert_allclose(matrix[:, free].sum(axis=0), 1.0, rtol=0, atol=1e-12)
    assert not matrix[leaves.blocked].any()
    assert not matrix[:, leaves.blocked].any()
    x = state(leaves)
    predictor = GaussianMixedHealpixAnalyse(kernels, SIGMA_KM)
    y = predictor.predict(x)
    assert y.sum() == pytest.approx(1.0, abs=1e-12)
    assert (y[leaves.blocked] == 0).all()
    np.testing.assert_allclose(y, matrix @ x, rtol=1e-12, atol=1e-15)


def test_backward_is_the_transpose(kernels, leaves):
    """Fails if backward applies the forward operator, or another transpose."""
    predictor = GaussianMixedHealpixAnalyse(kernels, SIGMA_KM)
    rng = np.random.default_rng(1)
    x, y = rng.random(len(leaves)), rng.random(len(leaves))
    ax, aty = predictor.predict(x), predictor.predict_backward(y)
    left, right = ax @ y, x @ aty
    assert abs(left - right) <= 1e-12 * abs(left)
    np.testing.assert_allclose(aty, dense(kernels.operator(SIGMA_KM)).T @ y, rtol=1e-12)
    # the mixed levels make the operator asymmetric: the transpose is not the forward
    assert np.abs(aty - predictor.predict(y)).max() > 1e-3 * np.abs(aty).max()


def test_operator_of_one_level_set_equals_the_library_call():
    """Fails if sigma is not sent in metres, or a default of the call drifts."""
    leaves = read_leaf_set(make_ds(river=False))
    assert set(leaves.levels) == {LEVEL} and leaves.blocked.any()
    kernels = MixedWaterKernels(leaves)
    direct = healpix_analyse.multiorder_filter_operator(
        leaves.levels,
        leaves.ids,
        sigma_m=SIGMA_KM * 1000.0,
        truncate=4.0,
        normalization="source",
        correction="lattice",
        blocked=leaves.blocked,
        shortest_path="scipy",
        ellipsoid="WGS84",
    )
    got = kernels.operator(SIGMA_KM)
    for a, b in zip(got, direct):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("land_handling", ["lattice", "none"])
def test_operator_from_stored_distances_equals_the_direct_build(land_handling):
    """Fails if the radius is not reused exactly, or if a setting is lost on the way."""
    leaves = read_leaf_set(make_ds(wet=True))
    max_step_km = 300.0
    kernels = MixedWaterKernels(
        leaves, land_handling=land_handling, max_step_km=max_step_km
    )
    for sigma_km in (30.0, 75.0):
        sigma_m = sigma_km * 1000.0
        truncate = max_step_km * 1000.0 / sigma_m
        assert truncate * sigma_m <= max_step_km * 1000.0
        direct = healpix_analyse.multiorder_filter_operator(
            leaves.levels,
            leaves.ids,
            sigma_m=sigma_m,
            truncate=truncate,
            normalization="source",
            correction=land_handling if land_handling == "lattice" else "none",
            blocked=leaves.blocked,
            wet_fraction=leaves.wet_fraction,
            shortest_path="scipy",
            ellipsoid="WGS84",
        )
        got = kernels.operator(sigma_km)
        np.testing.assert_array_equal(got.row_offsets, direct.row_offsets)
        np.testing.assert_array_equal(got.column_indices, direct.column_indices)
        np.testing.assert_array_equal(got.weights, direct.weights)  # bit-identical


def test_each_sigma_is_built_once_and_the_distances_once(monkeypatch, leaves):
    """Fails if a sigma is rebuilt, the transpose is not lazy, or distances are repeated."""
    spy = Spy(monkeypatch)
    direct = MixedWaterKernels(leaves)
    for _ in range(2):
        direct.operator(30.0)
        direct.operator(40.0)
    assert spy.calls["multiorder_filter_operator"] == 2
    assert spy.calls["transpose_filter_operator"] == 0
    for _ in range(2):
        direct.transpose(30.0)
    assert spy.calls["transpose_filter_operator"] == 1
    assert spy.calls["multiorder_water_distances"] == 0

    spy.calls.clear()
    shared = MixedWaterKernels(leaves, max_step_km=300.0)
    assert spy.calls["multiorder_water_distances"] == 1
    for sigma_km in (30.0, 40.0, 30.0, 40.0, 50.0):
        shared.operator(sigma_km)
    assert spy.calls["multiorder_water_distances"] == 1
    assert spy.calls["multiorder_filter_operator_from_distances"] == 3
    assert spy.calls["multiorder_filter_operator"] == 0


def test_the_cache_keeps_at_most_maxsize_sigmas(monkeypatch, leaves):
    """Fails if the cache grows with the number of sigmas, or evicts the wrong one."""
    spy = Spy(monkeypatch)
    kernels = MixedWaterKernels(leaves, maxsize=2)
    kernels.operator(30.0)
    kernels.operator(40.0)
    kernels.operator(30.0)  # 40 is now the least recently used
    kernels.operator(50.0)
    assert kernels.cached_sigmas == pytest.approx([30.0, 50.0])
    assert spy.calls["multiorder_filter_operator"] == 3
    kernels.operator(40.0)  # evicted: built again
    assert spy.calls["multiorder_filter_operator"] == 4
    assert len(kernels.cached_sigmas) == 2
    with pytest.raises(ValueError, match="maxsize"):
        MixedWaterKernels(leaves, maxsize=0)


def test_sphere_is_for_regression_and_warns_once():
    """Fails if the ellipsoid is not passed on, is not warned about, or can mismatch."""
    ds = make_ds(ellipsoid="sphere")
    with pytest.warns(UserWarning, match="sphere") as record:
        kernels = MixedWaterKernels(read_leaf_set(ds))
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no second warning
            op = kernels.operator(SIGMA_KM)
            kernels.operator(SIGMA_KM)
            kernels.transpose(SIGMA_KM)
    assert len(record) == 1
    leaves = kernels.leaf_set
    assert leaves.ellipsoid == "sphere"
    kwargs = {
        "sigma_m": SIGMA_KM * 1000.0,
        "truncate": 4.0,
        "normalization": "source",
        "correction": "lattice",
        "blocked": leaves.blocked,
        "shortest_path": "scipy",
    }
    sphere = healpix_analyse.multiorder_filter_operator(
        leaves.levels, leaves.ids, ellipsoid="sphere", **kwargs
    )
    wgs84 = healpix_analyse.multiorder_filter_operator(
        leaves.levels, leaves.ids, ellipsoid="WGS84", **kwargs
    )
    np.testing.assert_array_equal(op.weights, sphere.weights)
    assert not (
        wgs84.weights.shape == sphere.weights.shape
        and np.array_equal(wgs84.weights, sphere.weights)
    )
    with pytest.raises(ValueError, match="differs from the ellipsoid"):
        MixedWaterKernels(leaves, ellipsoid="WGS84")
    with pytest.raises(ValueError, match="differs from the ellipsoid"):
        MixedWaterKernels(read_leaf_set(make_ds()), ellipsoid="sphere")


def test_a_reordered_term_raises_before_any_computation(monkeypatch, leaves):
    """Fails if a term on the same leaves in another order is accepted or reordered."""
    spy = Spy(monkeypatch)
    kernels = MixedWaterKernels(leaves)
    predictor = GaussianMixedHealpixAnalyse(kernels, SIGMA_KM)
    ok = xr.DataArray(
        state(leaves), dims="cells", coords={"zuniq": ("cells", leaves.zuniq)}
    )
    assert predictor.predict(ok).sum() == pytest.approx(1.0)
    spy.calls.clear()
    kernels = MixedWaterKernels(leaves)
    predictor = GaussianMixedHealpixAnalyse(kernels, SIGMA_KM)
    shuffled = ok.isel(cells=slice(None, None, -1))
    for call in (predictor.predict, predictor.predict_backward):
        with pytest.raises(ValueError, match=r"differs from the kernel leaf set"):
            call(shuffled)
    with pytest.raises(ValueError, match=r"mask differs"):
        predictor.predict(ok, mask=(ok > 0).isel(cells=slice(None, None, -1)))
    assert sum(spy.calls.values()) == 0
    assert kernels.cached_sigmas == []


def test_predict_keeps_dtype_and_applies_the_mask(kernels, leaves):
    """Fails if float32 is promoted, or the mask is ignored."""
    predictor = GaussianMixedHealpixAnalyse(kernels, SIGMA_KM)
    x = state(leaves).astype("float32")
    mask = ~leaves.blocked & (np.arange(len(leaves)) % 2 == 0)
    full = predictor.predict(x)
    assert full.dtype == np.float32
    np.testing.assert_array_equal(
        predictor.predict(x, mask=mask), np.where(mask, full, 0)
    )


def test_the_library_error_about_the_leaf_set_is_passed_on_with_context():
    """Fails if an overlap is accepted, or the library message is lost."""
    parent = np.asarray(
        healpix_geo.nested.lonlat_to_healpix(
            np.array([10.0]), np.array([45.0]), LEVEL, ellipsoid="WGS84"
        ),
        dtype="uint64",
    )
    z = healpix_geo.nested.to_zuniq(
        np.array([parent[0], 4 * parent[0]], dtype="uint64"),
        np.array([LEVEL, LEVEL + 1], dtype="uint8"),
    )
    ds = xr.Dataset(coords={"zuniq": ("cells", np.sort(z), {"ellipsoid": "WGS84"})})
    kernels = MixedWaterKernels(read_leaf_set(ds))
    with pytest.raises(
        ValueError, match="cannot be used for the movement kernel.*overlaps"
    ):
        kernels.operator(SIGMA_KM)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"land_handling": "sea"}, "land_handling"),
        ({"shortest_path": "auto"}, "shortest_path"),
        ({"truncate": 0.0}, "truncate"),
    ],
)
def test_arguments_are_checked(leaves, kwargs, match):
    with pytest.raises(ValueError, match=match):
        MixedWaterKernels(leaves, **kwargs)


def test_the_factory_builds_the_predictor():
    """Fails if the method is unknown to the factory or settings are not passed on."""
    ds = make_ds()
    factory = helpers._get_predictor_factory(
        ds,
        None,
        ["cells"],
        "HealpixAnalyseMixedConv",
        normalization="source",
        land_handling="none",
        shortest_path="builtin",
        max_step_km=250.0,
    )
    first, second = factory(sigma=30.0), factory(sigma=50.0)
    assert isinstance(first, GaussianMixedHealpixAnalyse)
    assert first.kernels is second.kernels  # one cache for every sigma
    kernels = first.kernels
    assert (kernels.land_handling, kernels.shortest_path, kernels.max_step_km) == (
        "none",
        "builtin",
        250.0,
    )
    x = state(kernels.leaf_set)
    assert first.predict(x).sum() == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match='normalization="source"'):
        helpers._get_predictor_factory(
            ds, None, ["cells"], "HealpixAnalyseMixedConv", normalization="full_disc"
        )


def test_the_factory_is_cpu_only_for_this_method():
    """Fails if a GPU device is accepted: the cache and the transpose are numpy and scipy."""
    ds = make_ds()
    with pytest.raises(ValueError, match="runs on the CPU only"):
        helpers._get_predictor_factory(
            ds,
            None,
            ["cells"],
            "HealpixAnalyseMixedConv",
            device="cuda",
            normalization="source",
        )
    helpers._get_predictor_factory(
        ds,
        None,
        ["cells"],
        "HealpixAnalyseMixedConv",
        device="cpu",
        normalization="source",
    )


def test_a_sigma_wider_than_the_cap_is_refused_and_a_cut_is_accepted(leaves):
    """Fails if a sigma above max_step_km is accepted, or the cut case is refused."""
    kernels = MixedWaterKernels(leaves, max_step_km=100.0)
    for call in (kernels.operator, kernels.transpose):
        with pytest.raises(ValueError, match="wider than max_step_km.*Raise"):
            call(150.0)
    assert kernels.cached_sigmas == []
    # 4 * 60 km exceeds the cap: the Gaussian is cut at 100 km, which is accepted
    cut = kernels.operator(60.0)
    free = ~leaves.blocked
    np.testing.assert_allclose(dense(cut)[:, free].sum(axis=0), 1.0, atol=1e-12)
    kernels.operator(100.0)  # equal to the cap is allowed


def test_the_factory_refuses_max_sigma_above_the_cap_before_any_distance(monkeypatch):
    """Fails if max_sigma above max_step_km is accepted, or distances are computed first."""
    spy = Spy(monkeypatch)
    args = (make_ds(), None, ["cells"], "HealpixAnalyseMixedConv")
    with pytest.raises(ValueError, match="wider than max_step_km"):
        helpers._get_predictor_factory(
            *args, normalization="source", max_step_km=100.0, max_sigma=500.0
        )
    assert sum(spy.calls.values()) == 0
    helpers._get_predictor_factory(
        *args, normalization="source", max_step_km=100.0, max_sigma=100.0
    )


def test_the_factory_passes_the_cache_size_and_the_settings(monkeypatch):
    """Fails if a factory argument does not reach the kernels or the library."""
    spy_args = {}
    original = healpix_analyse.multiorder_filter_operator

    def spy(*args, **kwargs):
        spy_args.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(healpix_analyse, "multiorder_filter_operator", spy)
    factory = helpers._get_predictor_factory(
        make_ds(),
        3.0,
        ["cells"],
        "HealpixAnalyseMixedConv",
        normalization="source",
        shortest_path="builtin",
        kernel_cache_size=5,
    )
    kernels = factory(sigma=SIGMA_KM).kernels
    assert kernels.maxsize == 5 and kernels.truncate == 3.0
    kernels.operator(SIGMA_KM)
    assert spy_args["shortest_path"] == "builtin" and spy_args["truncate"] == 3.0


def test_the_factory_checks_the_ellipsoid_against_the_dataset():
    """Fails if the ellipsoid argument is not checked against the leaf set."""
    with pytest.raises(ValueError, match="differs"):
        helpers._get_predictor_factory(
            make_ds(),
            None,
            ["cells"],
            "HealpixAnalyseMixedConv",
            normalization="source",
            ellipsoid="sphere",
        )


def test_the_factory_refuses_land_barrier_for_this_method():
    """Fails if land_barrier is ignored silently by the mixed method."""
    with pytest.raises(ValueError, match="land_handling"):
        helpers._get_predictor_factory(
            make_ds(),
            None,
            ["cells"],
            "HealpixAnalyseMixedConv",
            normalization="source",
            land_barrier=True,
        )


def test_every_leaf_blocked_is_refused():
    """Fails if an empty operator is accepted (the next division would be by zero)."""
    ds = make_ds()
    ds["mask"] = ("cells", np.zeros(ds.sizes["cells"], dtype=bool))
    with pytest.raises(ValueError, match="every leaf is blocked"):
        MixedWaterKernels(read_leaf_set(ds))


def test_the_record_of_a_run_has_the_settings_and_not_the_kernels():
    """Fails if the kernels object is recorded as text, or a setting is lost."""
    factory = helpers._get_predictor_factory(
        make_ds(),
        3.0,
        ["cells"],
        "HealpixAnalyseMixedConv",
        normalization="source",
        land_handling="none",
        shortest_path="builtin",
        max_step_km=250.0,
        kernel_cache_size=4,
    )
    kwargs = helpers._update_params_dict(factory, {})["predictor_factory"]["kwargs"]
    assert "kernels" not in kwargs
    assert not any("object at 0x" in v for v in kwargs.values())
    assert kwargs["land_handling"] == "none"
    assert kwargs["shortest_path"] == "builtin"
    assert kwargs["max_step_km"] == "250.0"
    assert kwargs["truncate"] == "3.0"
    assert kwargs["kernel_cache_size"] == "4"
    assert kwargs["ellipsoid"] == "WGS84"


def test_the_helpers_refuse_a_mixed_grid_clearly(tmp_path):
    """Fails if a helper reaches a cell_ids lookup instead of the clear error."""
    ds = make_ds()
    kwargs = {
        "adjustment_factor": 1.0,
        "truncate": None,
        "maximum_speed": helpers.ureg.Quantity(1.0, "km/hour"),
        "tolerance": 1e-3,
    }
    with pytest.raises(ValueError, match="mixed-level grids.*optimize_pdf"):
        helpers.optimize_pdf(ds=ds, **kwargs)
    with pytest.raises(ValueError, match="mixed-level grids.*optimize_pdf"):
        helpers.optimize_pdf(
            ds=ds.drop_vars("zuniq"), conv_method="HealpixAnalyseMixedConv", **kwargs
        )
    for call in (
        lambda: helpers._build_estimator(ds, str(tmp_path), None),
        lambda: helpers.compute_states(ds=ds, target_root=str(tmp_path), chunks={}),
        lambda: helpers.decode_trajectories(
            ds=ds, target_root=str(tmp_path), chunks={}, save=False
        ),
    ):
        with pytest.raises(ValueError, match="mixed-level grids.*compute_states"):
            call()
