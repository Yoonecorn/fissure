"""Work that is shared or taken over between groups gives what each group would find for itself."""

from __future__ import annotations

import numpy as np
import pytest

native = pytest.importorskip("fissure._native._native", exc_type=ImportError)

from fissure._stats import _unimodal_sweep_py  # noqa: E402


@pytest.mark.parametrize("threads", [1, 5])
@pytest.mark.parametrize("packed", [False, True], ids=["rows", "sites that stand for several rows"])
@pytest.mark.parametrize("remembered", [False, True])
def test_neighbours_of_a_group_are_those_of_a_search_within_it(threads, packed, remembered):
    """Where the lists of the whole table are too short, and where distances are equal, too."""
    rng = np.random.default_rng(0)
    X = np.round(rng.normal(size=(3000, 4)) + 3.0 * rng.normal(size=(5, 4))[rng.integers(5, size=3000)], 1)
    spread = rng.exponential(0.2, len(X)) if packed else None
    sites, wide, k, columns = native.Source(X), 60, 40, 12
    known = np.empty((len(X), wide), np.uint16)
    with native.thread_scope(threads):
        native.call("fissure_ranked", sites.ref, spread, wide, columns, known, np.empty((len(X), columns)), None, None, None)
        for ids in (np.flatnonzero(X[:, 0] > 0.5), np.sort(rng.choice(len(X), 900, replace=False)), np.arange(len(X))):
            group, own = sites.select(ids), None if spread is None else spread[ids]
            results = []
            for name, more in (("fissure_ranked", None), ("fissure_ranked_among", known)):
                near, radii = np.empty((len(ids), k), np.uint16), np.empty((len(ids), columns))
                squares = np.empty((len(ids), k)) if remembered else None
                if more is None:
                    native.call(name, group.ref, own, k, columns, near, radii, None, None, squares)
                else:
                    native.call(name, group.ref, own, k, columns, more, *more.shape, ids, near, radii, squares)
                results.append((near, radii, squares))
            for a, b in zip(*results):
                assert (a is None and b is None) or np.array_equal(a, b)
    held = np.isin(known[ids], ids).sum(axis=1)
    assert held.min() >= k  # the last one is the whole table
    some = np.sort(rng.choice(len(X), 900, replace=False))
    assert np.isin(known[some], some).sum(axis=1).max() < k  # and these had to be searched for


@pytest.mark.parametrize("threads", [1, 5])
@pytest.mark.parametrize("apart", [0.5, 2.0])
def test_many_groups_have_the_peaks_of_each_alone(threads, apart):
    """More groups than are projected at a time, one of them at the mean of all."""
    rng = np.random.default_rng(5)
    k, far = 37, apart * rng.normal(size=(37, 6))
    label = np.sort(rng.integers(k, size=5000)).astype(np.int32)
    X = far[label] + rng.standard_t(4.0, size=(5000, 6))
    X[label == 5] += X[label != 5].mean(axis=0) - X[label == 5].mean(axis=0)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k) if (i + j) % 5 == 0]
    owner, margin = np.arange(len(X), dtype=np.uint32), np.empty(len(pairs))
    left, right = (np.array(side, np.int32) for side in zip(*pairs))
    with native.thread_scope(threads):
        native.call("fissure_unimodal_pairs", native.Source(X).ref, None, 0, owner, 4, label, k, left, right, len(pairs), margin)

    class Rows:
        shape = X.shape

        def __len__(self):
            return len(X)

        def _normalized(self, part):
            return X[part]

    alone = {(i, j): m for i, j, m in _unimodal_sweep_py(Rows(), owner, label, [np.flatnonzero(label == b) for b in range(k)], pairs)}
    assert 0 < len(alone) < len(pairs)
    np.testing.assert_allclose(margin, [alone.get(pair, -1.0) for pair in pairs], rtol=1e-9, atol=1e-9)


def test_an_arrangement_depends_neither_on_the_threads_nor_on_the_order_of_the_sites():
    from fissure._native._graph import contacts

    rng = np.random.default_rng(4)
    X = rng.normal(size=(2600, 7)) + 2.0 * rng.normal(size=(4, 7))[rng.integers(4, size=2600)]
    label, found = None, []
    for order, threads in ((1, 1), (1, 2), (1, 5), (1, 9), (-1, 5)):
        table = np.ascontiguousarray(X[::order])
        with native.thread_scope(threads):
            graph = contacts(native.Source(table), np.ones(len(X), np.int64), 7, None, shell=False)[0]
            label = graph.propose() if label is None else label
            layout = graph.arrange(np.ascontiguousarray(label[::order]), sites=table)
            found.append(layout.mouths([[b] for b in range(label.max() + 1)]))
    assert all(np.array_equal(found[0], other) for other in found[1:4])
    np.testing.assert_allclose(found[4], found[0], rtol=1e-9, atol=1e-12)


def test_contacts_from_known_neighbours_are_those_from_a_search():
    from fissure._native._graph import contacts

    rng = np.random.default_rng(5)
    X = rng.normal(size=(4000, 9)) * np.where(np.arange(4000) < 600, 1e-3, 1.0)[:, None]  # a dense core
    sites, count = native.Source(X), rng.integers(1, 5, size=len(X))
    spread = np.where(count > 1, rng.exponential(1e-7, len(X)), 0.0)
    whole = contacts(sites, count, 9, spread, shell=False)[0]
    listed = whole.known[0]  # by plain distance, though the contacts rank them on a clock of their own
    plain = np.empty_like(listed)
    native.call("fissure_ranked", sites.ref, spread, listed.shape[1], 1, plain, np.empty((len(X), 1)), None, None, None)
    assert np.array_equal(listed, plain)
    ids = np.flatnonzero(X[:, 0] > np.median(X[:, 0]))
    inner = np.arange(0, len(ids), 2)
    part = whole.among(ids, 2.0)
    for rows, known in ((ids, (whole.known[0], ids)), (ids[inner], tuple(part.among(inner, 1.0).known))):
        a, b = (contacts(sites.select(rows), count[rows], 9, spread[rows], shell=False, known=k)[0] for k in (None, known))
        assert all(np.array_equal(getattr(a, name), getattr(b, name)) for name in ("ptr", "col", "w", "v", "state")) and a.clock == b.clock
