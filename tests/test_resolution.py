"""Large tables: groups fitted again at their own resolution, row ids past 2^31, and refits after a graph."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

import fissure._core as python_core
import fissure._knn as python_knn
import fissure._support as python_support
from fissure._parts import doubled, keep_all, places, within

try:
    import fissure._native._core as native_core
    from fissure._native import _native, _support as native_support
except ImportError:
    pytest.skip("needs the compiled library", allow_module_level=True)

BOTH = pytest.mark.parametrize("core", [native_core, python_core], ids=["native", "python"])


@pytest.fixture
def small(monkeypatch):
    """Tables of 4,096 sites, so that packing starts at a size a test can afford."""
    for module in (native_core, native_support, python_core, python_support, python_knn):
        if hasattr(module, "CAPACITY"):
            monkeypatch.setattr(module, "CAPACITY", 4096)


def atlas(seed, gap=6.0, sep=5.5, n=8000, rare=60, d=16):
    """Three parents in contact, the last of them with two rare subtypes."""
    rng = np.random.default_rng(seed)
    parts = [rng.normal(size=(n, d)) for _ in range(3)] + [rng.normal(0.0, 0.35, (rare, d)) for _ in range(2)]
    parts[1][:, 0] += gap
    for part in parts[2:]:
        part[:, 1] += gap
    parts[3][:, 8] += sep
    parts[4][:, 9] += sep
    return np.vstack(parts).astype(np.float32), np.repeat(np.arange(5), [n, n, n, rare, rare])


def same(a, b):
    assert np.array_equal(a.labels_, b.labels_)
    assert np.array_equal(a.linkage_, b.linkage_)
    assert np.allclose(a._join_scores_, b._join_scores_, rtol=1e-12)
    for k in range(1, a.stats_["n_candidates"] + 1):
        assert np.array_equal(a.cut(k), b.cut(k))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_refined_trees_agree_between_backends(small, seed):
    X, y = atlas(seed)
    native, python = native_core.Fissure("cpu", n_threads=2).fit(X), python_core.Fissure("cpu", n_threads=2).fit(X)
    assert native.stats_ == python.stats_
    assert native.stats_["n_refined"] >= 1 and "n_components" not in native.stats_
    same(native, python)
    assert native.n_clusters_ == 5 and adjusted_rand_score(y, native.labels_) > 0.98
    (p, novelty), (q, other) = native.predict_proba(X[::37]), python.predict_proba(X[::37])
    assert np.allclose(p, q, atol=1e-6) and np.allclose(novelty, other, rtol=1e-9)


@BOTH
def test_refined_tree_is_one_hierarchy(small, core, tmp_path):
    X, _ = atlas(2)
    model = core.Fissure("cpu", n_threads=2).fit(X)
    K, M = model.n_clusters_, model.stats_["n_candidates"]
    assert model._children is not None and M > K
    # Every cut has the size asked for and refines the one before it.
    before = model.cut(1)
    for k in range(2, M + 1):
        now = model.cut(k)
        assert len(np.unique(now)) == k
        assert len(np.unique(np.stack([before, now]), axis=1).T) == k
        before = now
    assert np.array_equal(model.cut(K), model.labels_)
    query = X[::29]
    assert np.mean(model.predict(query) == model.labels_[::29]) > 0.99
    assert np.mean(model.predict(query, K + 1) == model.cut(K + 1)[::29]) > 0.98
    again = core.Fissure.load(model.save(tmp_path / "m"), device="cpu")
    assert np.array_equal(again.predict(query), model.predict(query))
    assert np.array_equal(again.predict(query, M), model.predict(query, M))
    assert np.allclose(again.predict_proba(query)[1], model.predict_proba(query)[1], rtol=1e-9)


@BOTH
def test_groups_that_fall_apart_when_fitted_again_stay_below_their_component(monkeypatch, core):
    """The parts of such a group join before their component meets the next one, although no contact links them."""
    for module in (native_core, native_support, python_core, python_support, python_knn):
        if hasattr(module, "CAPACITY"):
            monkeypatch.setattr(module, "CAPACITY", 512)
    rng = np.random.default_rng(1)
    corners = [(0.0, 0.0, 2500), (1.2, 0.0, 2500), (0.0, 1.2, 2500), (1.2, 1.2, 2500), (0.0, -2.0, 500)]
    X = np.vstack([rng.uniform(-1.0, 1.0, (n, 2)) * 0.5 + (x, y) for x, y, n in corners]).astype(np.float32)
    apart = np.repeat([0, 1], [10000, 500])
    model = core.Fissure("cpu", n_threads=2).fit(X)
    assert model.stats_["n_components"] == 2
    assert np.isinf(model._join_scores_).tolist() == [False] * (model.n_clusters_ - 2) + [True]
    assert adjusted_rand_score(apart, model.cut(2)) == 1.0


def test_refinement_ignores_threads_order_and_paging(small, tmp_path):
    X, _ = atlas(1)
    one = native_core.Fissure("cpu", n_threads=1).fit(X)
    assert one.stats_.get("n_refined", 0) >= 1
    for threads in (2, 5):
        same(one, native_core.Fissure("cpu", n_threads=threads).fit(X))
    order = np.random.default_rng(0).permutation(len(X))
    assert np.array_equal(native_core.Fissure("cpu", n_threads=2).fit(X[order]).labels_, one.labels_[order])
    np.save(tmp_path / "x.npy", X)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_native.RowStore, "capacity", X.nbytes // 3)
        same(one, native_core.Fissure("cpu", n_threads=2).fit(np.load(tmp_path / "x.npy", mmap_mode="r")))


@BOTH
def test_single_groups_stay_whole(small, core):
    rng = np.random.default_rng(5)
    for X in (rng.normal(size=(20000, 12)), rng.lognormal(0.0, 1.0, (20000, 12))):
        assert core.Fissure("cpu", n_threads=2).fit(X.astype(np.float32)).n_clusters_ == 1


@BOTH
@pytest.mark.parametrize("copies", [2, 4])
def test_copies_of_rows_are_no_lost_detail(small, core, copies):
    """Fewer and more rows than there are sites, but never more different ones: no group has anything to gain."""
    X, _ = atlas(1, n=600, rare=60)
    X = np.repeat(X, copies, axis=0)
    assert (len(X) > python_core.CAPACITY) == (copies == 4)
    model = core.Fissure("cpu", n_threads=2).fit(X)
    assert model.n_clusters_ > 1 and "n_refined" not in model.stats_


def test_copies_take_one_place():
    rows, count = np.array([1, 5, 5, 3]), np.array([1, 5, 5, 1])
    assert places(rows, count, None).tolist() == [1, 1, 1, 1]
    assert places(rows, count, np.array([0.0, 0.0, 0.1, 0.0])).tolist() == [1, 1, 5, 3]


def test_a_group_is_fitted_again_when_its_resolution_doubles():
    assert doubled([10, 10, 10, 60], [19, 20, 1000, 1000], 100).tolist() == [False, True, True, False]


@BOTH
def test_rare_groups_lost_in_packing_are_found_again(small, core):
    """Two rare groups that the packed table cannot show, as one table of full resolution does."""
    X, y = atlas(1, sep=4.5)
    refit = core.Fissure("cpu", n_threads=2).fit(X)
    with pytest.MonkeyPatch.context() as patch:
        for module in (native_core, python_core):
            patch.setattr(module, "doubled", lambda sites, rows, capacity: np.zeros(len(rows), bool))
        packed = core.Fissure("cpu", n_threads=2).fit(X)
    rare = y >= 3
    assert packed.n_clusters_ == 3 and refit.n_clusters_ == 5
    assert adjusted_rand_score(y[rare], refit.labels_[rare]) > 0.9


@BOTH
def test_no_group_loses_its_last_row(small, core):
    """Rows at a border may change sides, but never all rows of a group."""
    X, _ = atlas(1, sep=5.0, rare=120)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        model = core.Fissure("cpu", n_threads=2).fit(X)
    M = model.stats_["n_candidates"]
    assert np.bincount(model.labels_).min() > 0 and len(np.unique(model.cut(M))) == M
    assert np.isfinite(model._leaf_centres_raw_).all() and np.isfinite(model._cand_centres_raw_).all()


def test_rows_go_back_when_their_group_would_end():
    # Sites 0 and 1 are group 0, site 2 is group 1 and site 3 is group 2. Rows 3 and 4 have left site 2, row 5 site 3.
    owner = np.array([0, 1, 1, 1, 0, 2, 3], dtype=np.uint16)
    held = keep_all(np.array([0, 0, 1, 2]), owner, np.array([3, 4, 5]), np.array([2, 2, 3], dtype=np.uint16))
    assert owner.tolist() == [0, 1, 1, 1, 0, 2, 3] and held.tolist() == [2, 3, 1, 1]
    owner = np.array([0, 1, 1, 1, 0, 0, 3], dtype=np.uint16)
    held = keep_all(np.array([0, 0, 1, 2]), owner, np.array([3, 4, 5]), np.array([2, 2, 3], dtype=np.uint16))
    assert owner.tolist() == [0, 1, 1, 2, 2, 0, 3] and held.tolist() == [2, 2, 2, 1]


def test_merges_within_one_leaf():
    # Proposals 0..4; 0+2 -> 5, 1+3 -> 6, 5+4 -> 7. The sites below lie in proposals 0, 2 and 4.
    fine, merges = within(np.array([0, 2, 4, 5]), np.array([0, 1, 2, 3, 4, 2]), [(0, 2, 1.0), (1, 3, 2.0), (5, 4, 3.0)])
    assert fine.tolist() == [0, 1, 2, 1] and merges == [(0, 1, 1.0), (3, 2, 3.0)]


def test_row_ids_beyond_two_to_the_31(tmp_path):
    """Rows past 2^31 are rows of the matrix, never positions in the table of means."""
    n, far = (1 << 31) + 9, [3, (1 << 31) - 1, 1 << 31, (1 << 31) + 7]
    X = np.memmap(tmp_path / "far.bin", dtype=np.int8, mode="w+", shape=(n, 1))  # a sparse file
    X[far, 0] = [1, 2, 3, 4]
    index = np.array([*far, _native.OWN + 1], dtype=np.uint32)
    assert _native.OWN > n and _native.OWN + 65536 == 1 << 32
    table = np.array([[-1.0], [-2.0]])
    source = _native.Source(X, index, table=table)
    out = np.empty((len(index), 1))
    _native.call("fissure_load", source.ref, out)
    assert out[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0, -2.0]
    rows, _ = source.__reduce__()[1][:2]
    assert rows[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0, -2.0]


@BOTH
def test_coordinates_after_a_graph(core):
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(100, 4)), rng.normal(size=(100, 4)) + 12.0])
    block = np.kron(np.eye(2), np.ones((100, 100)))
    model = core.Fissure("cpu").fit_graph(block)
    with pytest.raises(ValueError, match="fit_graph"):
        model.predict(X)
    assert np.array_equal(model.fit(X).predict(X), model.labels_)


def test_a_worker_finishes_a_component_from_its_neighbours():
    """What a pool worker makes of one component searched on the GPU is what a fit of that component gives."""
    rng = np.random.default_rng(4)
    X = np.vstack([rng.normal(size=(300, 8)), rng.normal(size=(300, 8)) + 1.8])
    x = python_core.Rows(X)
    sites, owner, count, spread = python_core.quadrature(x, "cpu", return_spread=True)
    values = x.span()
    found = python_core._contacts(sites, "cpu", len(values), spread=spread)
    meta = x.origin, x.unit, x.mean, x.axes, x.shape, x.starts is not None, spread is not None
    z = python_core._fit_cc_from_knn_worker(("direct", meta, X, x.order, x.starts, spread, sites, count, owner, values, *found))[0]
    model = python_core.Fissure("cpu").fit(X)
    assert model.n_clusters_ == 2 and np.array_equal(z[owner], model.labels_)
