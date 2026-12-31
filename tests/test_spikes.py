"""Directions with more variance than noise has, and what the second look sees in them."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from fissure import Fissure
from fissure._core import Fissure as PyFissure
from fissure._spikes import Principal, spiked_axes


def hub_and_branches(seed, hub, branches, rows, d, distance):
    """Groups that all lie at one distance from a large one, each in a direction of its own and one that they share."""
    rng = np.random.default_rng(seed)
    label = np.r_[np.zeros(hub, np.int64), np.repeat(np.arange(1, branches + 1), rows)]
    X = rng.standard_normal((len(label), d))
    for j in range(branches):
        X[np.ix_(label == j + 1, [j, d - 1])] += distance / np.sqrt(2.0)
    return X, label


def test_groups_around_a_large_one_are_seen_in_the_directions_beyond_noise():
    """Twelve groups at 5 standard deviations from 12,000 rows: v0.27.0 reported a single cluster."""
    X, truth = hub_and_branches(2, 12000, 12, 256, 50, 5.0)
    model = Fissure("cpu", n_threads=2).fit(X.astype(np.float32))
    assert model.n_clusters_ == 13 and adjusted_rand_score(truth, model.labels_) > 0.9


def test_directions_beyond_noise_do_not_depend_on_axes_backend_or_empty_columns():
    X, truth = hub_and_branches(7, 1600, 6, 120, 32, 5.0)
    labels = Fissure("cpu", n_threads=2).fit(X).labels_
    assert adjusted_rand_score(truth, labels) > 0.9
    turn = np.linalg.qr(np.random.default_rng(1).standard_normal((32, 32)))[0]
    for other in (PyFissure("cpu", n_threads=2).fit(X), Fissure("cpu", n_threads=2).fit(X @ turn), Fissure("cpu", n_threads=2).fit(np.c_[X, np.zeros((len(X), 200))])):
        assert adjusted_rand_score(labels, other.labels_) == 1.0
    # More columns than rows, where the axes come from the products of the rows.
    few = np.r_[0:60, 1600:1660]
    padded = np.c_[X[few], np.zeros((len(few), 200))]
    rows = np.ones(len(few))
    a, b = (spiked_axes(Principal(x, rows, np.linalg.eigh, np.matmul)) for x in (X[few], padded))
    np.testing.assert_allclose(b[1][:32] @ b[1][:32].T, a[1] @ a[1].T, atol=1e-10)
    assert not b[1][32:].any()


@pytest.mark.parametrize("core", [Fissure, PyFissure])
def test_one_cell_type_of_uneven_depth_stays_whole(core):
    """Counts of one type from 1,000 to 4,000 molecules, in which single genes that are on or off make lumps."""
    rng = np.random.default_rng(902)
    rng.lognormal(np.log(2000), 0.5, 1500)  # unused, but without this draw it is not the table that an earlier attempt split
    share = rng.dirichlet(np.ones(200))
    n = 6000 if core is Fissure else 1500
    counts = rng.poisson(np.linspace(1000, 4000, n)[:, None] * share).astype(float)
    logs = np.log1p(1e4 * counts / counts.sum(1, keepdims=True)).astype(np.float32)
    assert core("cpu", n_threads=2).fit(logs).n_clusters_ == 1
