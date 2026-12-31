"""``predict`` asks only the groups that can hold the largest vote, and has to name the same cluster as all votes together."""

from __future__ import annotations

import numpy as np
import pytest

from fissure import Fissure
from fissure._core import Fissure as PyFissure

BACKENDS = list(dict.fromkeys([Fissure, PyFissure]))


class _Asked:
    """A group whose votes are known, and which counts the rows it is asked about."""

    def __init__(self, votes):
        self.votes, self.n_clusters_, self.rows = votes, votes.shape[1], 0

    def _vote_raw(self, raw, **_):
        self.rows += len(raw)
        return self.votes[raw[:, 0].astype(int)], None


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: b.__module__)
@pytest.mark.parametrize("sharp", [0.3, 1.0, 5.0])
def test_the_winner_among_the_groups_asked_wins_among_all(backend, sharp):
    rng = np.random.default_rng(0)
    n, sizes = 4000, [1, 4, 2, 1, 7, 3]
    share = rng.dirichlet(np.full(len(sizes), 1.0 / sharp), n).astype(np.float32)
    share[:50] = np.eye(len(sizes), dtype=np.float32)[rng.integers(len(sizes), size=50)]
    model, start = object.__new__(backend), np.cumsum([0] + sizes)
    model._children = [_Asked(rng.dirichlet(np.full(k, 1.0 / sharp), n).astype(np.float32)) for k in sizes]
    model._cc_leaf_maps, model.n_clusters_ = [np.arange(a, b) for a, b in zip(start, start[1:])], start[-1]
    every = np.hstack([share[:, [c]] * child.votes for c, child in enumerate(model._children)])
    found = model._leading(np.arange(n, dtype=float)[:, None], share)
    assert np.array_equal(found.argmax(axis=1), every.argmax(axis=1))
    np.testing.assert_allclose(found.max(axis=1), every.max(axis=1), rtol=1e-6)
    asked = sum(child.rows for child in model._children)
    assert asked < (0.9 if sharp < 1.0 else 0.6) * n * sum(k > 1 for k in sizes)


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: b.__module__)
def test_predict_names_the_cluster_with_the_largest_vote(backend, monkeypatch):
    """Groups far apart are fitted one by one; new points lie in them, between them and beyond."""
    rng = np.random.default_rng(1)
    centre = np.zeros((7, 6))
    centre[:, 0], centre[:, 1] = [0, 0, 60, 60, -80, -80, 150], [0, 5, 0, 5, 0, 5, 0]
    X = np.vstack([c + rng.normal(size=(400, 6)) for c in centre]).astype(np.float32)
    new = np.vstack([X[::5], 60.0 * rng.normal(size=(500, 6))]).astype(np.float32)
    model = backend("cpu").fit(X)
    assert model._children is not None and max(child.n_clusters_ for child in model._children) > 1
    asked, votes = [], type(model)._vote_raw

    def counted(self, raw, **k):
        if self is not model and self.n_clusters_ > 1:
            asked[-1] += len(raw)
        return votes(self, raw, **k)

    monkeypatch.setattr(type(model), "_vote_raw", counted)
    asked.append(0)
    largest = model.predict_proba(new)[0].argmax(axis=1)
    asked.append(0)
    assert np.array_equal(model.predict(new), largest)
    assert 0 < asked[1] < asked[0]
    assert np.array_equal(model.predict(new, n_clusters=4), model._leaf_to_coarse_map(4)[largest])


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: b.__module__)
def test_votes_that_single_precision_loses_are_not_asked_for(backend, monkeypatch):
    rng = np.random.default_rng(2)
    n, sizes = 600, [1, 3, 2, 4]
    share = 10.0 ** rng.uniform(-14.0, 0.0, (n, len(sizes)))
    share[np.arange(n), rng.integers(len(sizes), size=n)] = 1.0
    share /= share.sum(axis=1, keepdims=True)

    class Known(_Asked):
        def _vote_raw(self, raw, **_):
            return super()._vote_raw(raw)[0], np.full(len(raw), 2.0)

    model, start = object.__new__(backend), np.cumsum([0] + sizes)
    model._children = [Known(rng.dirichlet(np.ones(k), n)) for k in sizes]
    for child in model._children:
        child._children = None
    model._cc_leaf_maps, model.n_clusters_ = [np.arange(a, b) for a, b in zip(start, start[1:])], start[-1]
    model._cc_labels_ref, model._cc_cand_maps = None, None
    monkeypatch.setattr(backend, "_vote", lambda self, *_, **__: (share, None))
    monkeypatch.setattr(backend, "_transform", lambda self, raw: raw, raising=False)
    found, novelty = backend._vote_raw(model, np.arange(n, dtype=float)[:, None])
    every = np.hstack([share[:, [c]] * child.votes for c, child in enumerate(model._children)])
    assert np.abs(found - every).max() < 1.2e-7 and np.abs(novelty - 2.0).max() < 1e-6
    asked = sum(child.rows for child in model._children)
    assert np.count_nonzero(share > 1e-7) <= asked <= np.count_nonzero(share > 5e-8) < 0.8 * share.size
