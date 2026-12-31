"""Groups that stay whole on their own: how far apart they are reported, and how they came together."""

from __future__ import annotations

import functools
import heapq
import math
import warnings
from types import SimpleNamespace

import numpy as np


class Part:
    """Sites that stay one group on their own rows and contacts.

    ``home`` is the group of the first pass they come from, ``centre`` their
    mean and ``error`` its expected squared error. ``proposal`` and ``merges``
    tell how they came together.
    """

    __slots__ = ("sites", "home", "count", "centre", "error", "proposal", "merges")

    def __init__(self, sites, home, count, centre, error, proposal, merges):
        self.sites, self.home, self.count, self.centre, self.error = sites, home, count, centre, error
        self.proposal, self.merges = proposal, merges


def name(parts, n):
    """The part of every site."""
    label = np.empty(n, np.int32)
    for i, part in enumerate(parts):
        label[part.sites] = i
    return label


def _union(n, a, e, m, b, f):
    """Rows, mean and its expected squared error of n rows about a and m rows about b."""
    gap = b - a
    scatter = e * n * (n - 1.0) + f * m * (m - 1.0) + float(gap @ gap) * n * m / (n + m)
    return n + m, a + gap * (m / (n + m)), scatter / ((n + m) * (n + m - 1.0))


def tell(parts):
    """Rows, mean and its expected squared error of every part."""
    return tuple(np.array(values, dtype=float) for values in zip(*((p.count, p.centre, p.error) for p in parts)))


def _beta_sym_tail(z: float, p: int) -> float:
    """Exact finite symmetric two-sided Beta tail 2 * I_z(p, p) for 0 <= z <= 0.5."""
    if z <= 0.0 or p < 1:
        return 0.0
    if z >= 0.5:
        return 1.0
    v = 1.0 - z
    log_c = math.lgamma(2 * p) - math.lgamma(p + 1) - math.lgamma(p)
    log_t0 = math.log(2.0) + log_c + p * math.log(z) + (p - 1) * math.log(v)
    if log_t0 < -745.0:
        return 0.0
    term = math.exp(log_t0)
    tail = term
    ratio = z / v
    for k in range(p, 2 * p - 1):
        term *= ratio * (2 * p - 1 - k) / (k + 1)
        tail += term
        if tail >= 1.0:
            return 1.0
    return min(1.0, tail)


def _common_time(limit: float, within: float, p: int, m: int) -> float:
    """Overlap length of two diffusion clocks: discounts remote-inflated grain limits."""
    if within >= limit or limit <= 0.0 or p < 1 or m < 1:
        return limit
    if within <= 0.0:
        return within
    ratio = math.sqrt(within / limit)
    tail = _beta_sym_tail(ratio / (1.0 + ratio), p)
    if tail >= 1.0:
        return limit
    logp = m * math.log1p(-tail)
    return within + (limit - within) * (-math.expm1(logp))


def meet(told, limit, links=None):
    """Join the closest two parts while they are one.

    ``limit`` is, for every part, the squared distance up to which it and
    another equal one are reported as one, and ``links`` are the parts that
    each part may join: any, when left out. In general the rows of the union
    have to be close to the centre of either part, in mean square: a small part
    beside a large one is as far from nearly all of them as the two are apart,
    one of two equal parts only from half of them. Returns the part that each
    part has joined and the joins in order, with their negative share of that
    distance.
    """
    count, centre, error = map(list, told)
    k = len(count)
    links = [set(range(k)) - {i} for i in range(k)] if links is None else links
    age, into, joins = [0] * k, list(range(k)), []

    def entry(i, j):
        i, j = min(i, j), max(i, j)
        gap = centre[i] - centre[j]
        others = max(count[i], count[j]) / (count[i] + count[j])
        apart = 2.0 * others * (float(gap @ gap) - error[i] - error[j])
        share = apart / limit[i] if limit[i] > 0.0 else math.inf if apart > 0.0 else 0.0
        return share, i, j, age[i], age[j]

    heap = [entry(i, j) for i in range(k) for j in links[i] if i < j]
    heapq.heapify(heap)
    while heap and heap[0][0] <= 1.0:
        share, i, j, a, b = heapq.heappop(heap)
        if into[i] != i or into[j] != j or age[i] != a or age[j] != b:
            continue
        joins.append((i, j, 0.0 - max(0.0, share)))
        count[i], centre[i], error[i] = _union(count[i], centre[i], error[i], count[j], centre[j], error[j])
        into[j], age[i] = i, age[i] + 1
        for h in links[j] - {i}:
            links[h].discard(j)
            links[h].add(i)
        links[i] = (links[i] | links[j]) - {i, j}
        for h in links[i]:
            heapq.heappush(heap, entry(i, h))
    for i in range(k):
        while into[i] != into[into[i]]:
            into[i] = into[into[i]]
    return into, joins


def level(parts, ptr, col, reach):
    """Report parts of one group apart from half the typical distance of two rows on.

    ``ptr`` and ``col`` list the parts that each part touches and ``reach`` is,
    for every group, the squared distance up to which two of its parts are
    reported as one. Returns what ``meet`` does.
    """
    links = [{int(j) for j in col[ptr[i]:ptr[i + 1]] if j != i and parts[j].home == part.home} for i, part in enumerate(parts)]
    return meet(tell(parts), [float(reach[part.home]) for part in parts], links)


def unite(parts, into, joins, n):
    """One part for every name, and how it came together. ``n`` is the number of sites."""
    out = []
    for name in sorted(set(into)):
        own = [i for i, j in enumerate(into) if j == name]
        if len(own) == 1:
            out.append(parts[name])
            continue
        at = {i: t for t, i in enumerate(own)}
        some = [parts[i] for i in own]
        _, fine, merges = assemble(some, [0] * len(own), [(at[i], at[j], margin) for i, j, margin in joins if i in at], n)
        sites = np.sort(np.concatenate([part.sites for part in some]))
        whole = functools.reduce(lambda a, b: _union(*a, *b), zip(*tell(some)))
        out.append(Part(sites, parts[name].home, *whole, fine[sites], merges))
    return out


def elsewhere(label, count, place, spread):
    """Rows, mean and its expected squared error of the sites of every label."""
    order = np.argsort(label, kind="stable")
    first = np.searchsorted(label[order], np.arange(label.max() + 1))

    def total(values):
        return np.add.reduceat(values[order], first, axis=0)

    count, square = np.asarray(count, dtype=float), np.einsum("ij,ij->i", place, place)
    mass = total(count)
    centre = total(count[:, None] * place) / mass[:, None]
    scatter = total(count * (square if spread is None else square + spread)) / mass - np.einsum("ij,ij->i", centre, centre)
    return mass, centre, np.maximum(0.0, scatter) / np.maximum(1.0, mass - 1.0)


def moved(told, there, here):
    """What ``tell`` gives, from one frame to another: location, unit and mean of either."""
    (count, centre, error), (origin, unit, mean), (start, size, shift) = told, there, here
    return count, (centre + mean) * (unit / size) + (origin - start) / size - shift, error * (unit / size) ** 2


def grain(own, others):
    """The squared distance up to which parts of a group share one name, when few directions show them.

    A border that shows in few directions only gets a name of its own from half
    the typical squared distance on that lies between its group and the others.
    ``others`` lists tables of groups, as ``tell`` gives them, each with the
    number of the one that is left out. Without any there is nothing to compare
    with, and every part has its own name.
    """
    apart, weight = np.empty(0), np.empty(0)
    for (count, centre, error), but in others:
        gap = centre - own.centre
        far = np.maximum(0.0, np.einsum("ij,ij->i", gap, gap) - error - own.error)
        apart, weight = np.concatenate((apart, np.delete(far, but))), np.concatenate((weight, np.delete(count, but)))
    if not len(apart):
        return None
    order = np.argsort(apart, kind="stable")
    below = np.cumsum(weight[order])
    distant = 0.5 * float(apart[order[np.searchsorted(below, 0.5 * below[-1])]])
    n_own = int(getattr(own, "count", 0))
    if n_own <= 1:
        return distant
    p_clk = min(n_own - 1, math.ceil(2.0 * math.log(n_own)))
    m_clk = n_own * (n_own - 1) // 2
    return _common_time(distant, 0.5 * n_own * own.error, p_clk, m_clk)


def doubled(sites, places, capacity):
    """Which groups a fit of their own would show at twice the resolution or more.

    ``sites`` and ``places`` count what the packed table spends on every group
    and what the group takes up. A table of its own has one site per place, up
    to its capacity. A group that gains less than a doubling is already seen
    nearly as well as it can be, and as every pass at least doubles the
    resolution, the number of passes over any row is at most the binary
    logarithm of the places per site that the first one began with.
    """
    return np.minimum(places, capacity) >= 2 * np.asarray(sites)


def places(rows, count, spread):
    """At most how many places the ``rows`` of every site take up.

    A site was made of ``count`` rows. Without a ``spread`` they are copies of
    one row, and a finer table shows them at one place as well.
    """
    if spread is None:
        return np.ones(len(rows), dtype=np.int64)
    return np.where((spread > 0.0) | (np.asarray(count) == 1), rows, 1)


def keep_all(proposal, owner, rows, sites):
    """Rows of every site after some ``rows`` have left ``sites`` for others, with every proposed group still there.

    A row at a border may follow its neighbours into another group, but the
    group was found on the evidence of all of its rows. If the last of them
    would leave, all go back.
    """
    while True:
        held = np.bincount(owner, minlength=len(proposal)).astype(np.int64)
        gone = np.bincount(proposal, weights=held) == 0
        if not gone.any():
            return held
        back = gone[proposal[sites]]
        owner[rows[back]] = sites[back]


def within(own, proposal, merges):
    """The proposals of the sites of one leaf, and the merges that made them one."""
    ids, fine = np.unique(proposal[own], return_inverse=True)
    first = int(proposal.max()) + 1
    at, out = {int(i): t for t, i in enumerate(ids)}, []
    for t, (i, j, margin) in enumerate(merges):
        if i in at and j in at:
            at[first + t] = len(ids) + len(out)
            out.append((at[i], at[j], margin))
    return fine.astype(np.int32), out


def whole(parts):
    """Rows, mean and its expected squared error of all parts together."""
    count, centre, error = functools.reduce(lambda a, b: _union(*a, *b), zip(*tell(parts)))
    return SimpleNamespace(count=count, centre=centre, error=error)


def names(families):
    """Names for the leaves of all groups: the leaves, the leaf that each has joined, and the joins in order.

    Every family comes with the squared distance up to which its leaves share a name.
    """
    parts, into, joins = [], [], []
    for leaves, near in families:
        first, found, more = len(parts), range(len(leaves)), []
        if len(leaves) > 1 and near is not None:
            found, more = meet(tell(leaves), [near] * len(leaves))
        parts += leaves
        into += [first + i for i in found]
        joins += [(first + i, first + j, margin) for i, j, margin in more]
    return parts, into, joins


def assemble(parts, into, joins, n):
    """Labels, proposals and merges of the whole table from those of its parts."""
    order = {i: g for g, i in enumerate(sorted(set(into)))}
    z, fine, leaves = np.empty(n, np.int32), np.empty(n, np.int32), [0]
    for i, part in enumerate(parts):
        z[part.sites], fine[part.sites] = order[into[i]], leaves[-1] + part.proposal
        leaves.append(leaves[-1] + int(part.proposal.max()) + 1)
    merges, top = [], []
    for part, first, last in zip(parts, leaves, leaves[1:]):
        # A node is a leaf, or a merge counted from the last leaf on.
        shift = leaves[-1] + len(merges) - (last - first)
        merges += [(*(v + (first if v < last - first else shift) for v in pair), margin) for *pair, margin in part.merges]
        top.append(leaves[-1] + len(merges) - 1 if part.merges else first)
    for i, j, margin in joins:
        merges.append((top[i], top[j], margin))
        top[i] = leaves[-1] + len(merges) - 1
    return z, fine, merges

def tell_few_rows(model) -> None:
    """Say so where one cluster is all that a table of a few repeated rows can give.

    With no more distinct rows than the pilot neighbourhood holds, each is a
    neighbour of all others, and repeats leave no distance to compare theirs with.
    """
    n, rows = int(model.stats_["n_observations"]), int(model.stats_["n_graph_sites"])
    if model.n_clusters_ == 1 and 1 < rows < n and rows <= 1 + math.ceil(2.0 * math.log(n)):
        warnings.warn(
            f"The table has only {rows} distinct rows, repeated exactly. There is no spread within them to judge "
            "their distances by, so they are one cluster, as the categories of a one-hot column are. "
            "If each distinct row is a group, use numpy.unique(X, axis=0, return_inverse=True).",
            UserWarning,
            stacklevel=3,
        )
