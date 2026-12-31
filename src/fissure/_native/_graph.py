"""Neighbourhood scale and the reversible contact measure of a set of sites."""

from __future__ import annotations

import math

import numpy as np

from . import _native


def _prediction_width(dilation, n, pilot, dimension):
    """Balance relative sampling error k0/k with first-order boundary bias.

    Conditional on a uniform ball, mean log(R/r) estimates 1/d. Restrict d to
    [1, affine rank]. Estimate the local dilation beyond ambient using the
    fraction of the support not already covered by this pilot.
    """
    ambient = 1.0 / dimension
    local = min(1.0, max(ambient, dilation)) if dilation >= 0.0 else ambient
    covered = pilot / (n - 1)
    inverse = covered * ambient + (1.0 - covered) * local
    mass = 2.0 * math.log(n)
    return math.ceil(min(n - 1, mass * (n / mass) ** (inverse / (1.0 + inverse))))


def contacts(sites, count, dimension, spread=None, *, shell=True, known=None):
    """Return the contact measure and (when ``shell=True``) the frozen prediction scale of each site.

    ``known`` holds the ranked neighbours of a larger table in the same frame
    and which of its sites these are.
    """
    n = len(sites)
    pilot = min(n - 1, math.ceil(2.0 * math.log(n)))
    # Allocation estimate only. A wider supported width is always honoured.
    room = min(n - 1, math.ceil(pilot * math.sqrt(pilot)))
    while True:
        idx = np.empty((n, room), np.uint16)
        plain = (idx if spread is None else np.empty((n, room), np.uint16)) if shell else None
        radii = np.empty((n, pilot))
        dilation = np.empty(1) if shell else None
        # Reuse the ordered squared distances while they fit in the space
        # of two numerical tiles. Wider neighborhoods are remeasured.
        saved = np.empty((n, room)) if n * room * 8 <= 64 * 1024**2 else None
        if known is None or shell:
            _native.call("fissure_ranked", sites.ref, spread, room, pilot, idx, radii, plain, dilation, saved)
        else:
            _native.call("fissure_ranked_among", sites.ref, spread, room, pilot, known[0], *known[0].shape, known[1], idx, radii, saved)
        clock_tau = np.empty(n, np.float64)
        active = np.zeros(1, np.int64)
        _native.serial("fissure_clock", idx, radii, n, room, pilot, clock_tau, active)
        has_clock = bool(active[0])
        valid, near = None, idx
        if has_clock:
            near = idx.copy()
            if shell and plain is idx:
                plain = idx.copy()
            valid = np.empty(n, np.int64)
            _native.call("fissure_reorder", sites.ref, spread, room, pilot, idx, radii, saved, clock_tau, pilot, valid, 1)
        width, inverse = np.empty(n), np.empty(n)
        population, state = np.empty(n, np.int64), np.empty(n, np.int64)
        _native.call("fissure_balance", idx, radii, n, room, pilot, float(dimension), width, population, inverse, state)
        columns = math.ceil(width.max())
        probe = min(n - 1, columns + 1)
        frozen = _prediction_width(float(dilation[0]), n, pilot, dimension) if shell else 0
        if max(probe, frozen) <= room:
            if has_clock and (valid < probe).any():
                _native.call("fissure_reorder", sites.ref, spread, room, pilot, idx, radii, saved, clock_tau, probe, valid, 0)
            del radii
            break
        del radii
        room = max(probe, frozen)
    graph = _native.Contacts(sites, spread, count, idx, columns, width, population, inverse, state, saved, clock_tau if has_clock else None)
    graph.known = near, np.arange(n)
    if not shell:
        return graph, 0, None, None
    rho, tau = np.empty(n), np.empty(n)
    _native.call("fissure_shell", sites.ref, plain, room, frozen, rho, tau)
    del plain
    return graph, frozen, rho, tau


def query(reference, points, k):
    """Exact nearest references of each point; equal distances use the lower id."""
    idx, d2 = np.empty((len(points), k), np.int32), np.empty((len(points), k))
    if len(points):
        _native.call("fissure_nearest", reference.ref, points.ref, None, k, idx, d2)
    return idx, np.sqrt(np.maximum(0.0, d2))


def shell(dist):
    """Local scale of a query from its sorted reference distances."""
    rho = dist[:, 0]
    nearest = rho * rho
    excess = (dist - rho[:, None]) * (dist + rho[:, None])
    shell2 = np.median(excess, axis=1)
    eps = np.finfo(np.float64).eps
    return rho.copy(), np.maximum(shell2, eps * (nearest + eps))
