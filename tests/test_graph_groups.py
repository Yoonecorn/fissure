"""Groups of a precomputed graph: what its edges support, and how they are joined into a hierarchy."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from scipy.special import gammaln

from fissure import Fissure
from fissure._core import Fissure as PyFissure
from fissure._graph_embed import _linkage, supported

BACKENDS = list(dict.fromkeys([Fissure, PyFissure]))


def _blocks(sizes, inside, across, seed=0, weighted=False):
    """A graph whose edges depend on nothing but the blocks of their ends."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(len(sizes)), sizes)
    A = np.triu(rng.random((len(y), len(y))) < np.where(y[:, None] == y, inside, across), 1) * (rng.gamma(2.0, 0.5, (len(y), len(y))) if weighted else 1.0)
    return sparse.csr_matrix(A + A.T), y


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: b.__module__)
@pytest.mark.parametrize("sizes, inside, across", [((150, 150), 0.25, 0.005), ((200, 200), 0.2, 0.01), ((500, 500), 0.15, 0.002), ((150, 150, 150), 0.25, 0.005),
                                                   ((100, 100, 100, 100), 0.25, 0.005), ((900, 100), 0.1, 0.005), ((400, 25), 0.4, 0.01), ((300,), 0.1, 0.0)])
def test_blocks_of_a_random_graph_stay_whole(backend, sizes, inside, across):
    for seed in range(2):
        A, y = _blocks(sizes, inside, across, seed)
        model = backend("cpu").fit_graph(A)
        assert model.n_clusters_ == len(sizes)
        assert len(np.unique(np.c_[y, model.labels_], axis=0)) == len(sizes)


def test_edges_decide_between_one_group_and_two():
    """The evidence is the likelihood of the edges given all degrees, less the cost of the labels, at any scale of the weights."""
    A, y = _blocks((60, 60), 0.3, 0.02, weighted=True)
    halves = y * 2 + np.tile([0, 1], 60)  # each block cut at random
    for scale in (1.0, 1e-6, 1e6):
        found = supported(A * scale, halves)
        assert found.max() == 1 and len(np.unique(np.c_[y, found], axis=0)) == 2
    for across in np.linspace(0.02, 0.3, 8):
        A, y = _blocks((60, 60), 0.3, across)
        count = sparse.csr_matrix((np.ones(120), (y, np.arange(120))))
        e = (count @ A @ count.T).toarray()
        gain = 0.5 * np.sum(e * np.log(e * e.sum() / np.outer(e.sum(0), e.sum(0)))) - (gammaln(121) - 2 * gammaln(61))
        assert (supported(A, y).max() == 1) == (gain >= 0.0)


@pytest.mark.parametrize("seed", range(8))
def test_the_pair_with_the_least_support_is_joined_until_all_are_supported(seed):
    rng = np.random.default_rng(seed)
    A, y = _blocks((90, 60, 30), 0.3, 0.03 + 0.01 * seed, seed, weighted=seed % 2 == 1)
    label = np.unique(y * 4 + rng.choice(4, len(y), p=[0.55, 0.25, 0.15, 0.05]), return_inverse=True)[1].astype(np.int32)
    ends = A.sum() / A.multiply(A).sum()
    want = label.copy()
    while True:
        gain = {}
        for a in np.unique(want):
            for b in np.unique(want[want > a]):
                side = [np.flatnonzero(want == c) for c in (a, b)]
                e = ends * np.array([[A[i][:, j].sum() for j in side] for i in side])
                if e[0, 1] > 0.0:
                    n = [len(i) for i in side]
                    gain[a, b] = 0.5 * np.nansum(e * np.log(np.where(e > 0.0, e * e.sum() / np.outer(e.sum(0), e.sum(0)), 1.0))) - (gammaln(sum(n) + 1) - gammaln(n[0] + 1) - gammaln(n[1] + 1))
        if not gain or min(gain.values()) >= 0.0:
            break
        a, b = min(gain, key=gain.get)
        want[want == b] = a
    found = supported(A, label)
    assert found.max() < label.max()
    np.testing.assert_array_equal(found, np.unique(want, return_inverse=True)[1])


def test_isolated_vertices_and_unconnected_groups_take_no_table_of_all_pairs():
    model = Fissure("cpu").fit_graph(sparse.csr_matrix((30000, 30000)))  # a dense table would need 29 GB
    assert model.n_clusters_ == 30000 and len(model.linkage_) == 29999
    assert len(np.unique(model.cut(7))) == 7


@pytest.mark.parametrize("seed", range(6))
def test_the_two_closest_groups_are_joined_first(seed):
    rng = np.random.default_rng(seed)
    n, k = 200, 14
    A = sparse.random(n, n, density=0.004 * (1 + seed), random_state=seed, data_rvs=np.ones if seed % 2 else rng.random)
    A = sparse.csr_matrix(A + A.T)
    A.setdiag(0.0)
    label = np.sort(rng.integers(k, size=n))
    member = np.eye(k)[label]
    w, size, alive, height = member.T @ A.toarray() @ member, member.sum(axis=0), list(range(k)), 0.0
    np.fill_diagonal(w, 0.0)
    for left, right, at, count in _linkage(A, label, k):
        best = max(((w[a, b] / (size[a] * size[b]), -a, -b) for a in alive for b in alive if a < b))
        u, v = int(left), int(right)
        if best[0] > 0.0:
            assert (u, v) == (-best[1], -best[2]) and at == pytest.approx(max(height, 1.0 / (1.0 + best[0])))
        assert at >= height and count == size[u] + size[v]
        height, alive = at, [a for a in alive if a not in (u, v)] + [len(size)]
        w = np.pad(w, (0, 1))
        w[-1, :-1] = w[:-1, -1] = w[u, :-1] + w[v, :-1]
        size = np.append(size, count)
    assert alive == [2 * k - 2] and size[-1] == n


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: b.__module__)
def test_the_few_distinct_places_of_a_graph_are_no_warning(backend, recwarn):
    """Vertices of one clique have the same coordinates. Their edges are the data, not a table of repeated rows."""
    for small in range(2, 7):
        for large in range(small, 12):
            y = np.arange(small + large) < small
            backend("cpu").fit_graph(sparse.csr_matrix(np.where(y[:, None] == y, 1.0, 0.05) * (1.0 - np.eye(len(y)))))
    assert not [w for w in recwarn if "distinct rows" in str(w.message)]
