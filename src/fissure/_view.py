"""A completed held-out second look at the groups of a table (KCSODG, zero-P).

In many dimensions the noise of all of them together decides which rows are
neighbours, and a border that is plain in a few directions drowns in it. The
settled pieces of the walk and the full-D first-look groups span a low-noise
subspace where contacts are denoised while places, spreads and motions remain
in full dimension.
"""

from __future__ import annotations

from functools import cached_property
import math
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ._parts import Part, assemble, elsewhere, grain, level, meet, name, names, tell, unite, whole
from ._spikes import Principal, spiked_axes


def _halves(place, count, contacts):
    """Two halves of the sites that know nothing of each other, canonically ordered by
    strictly Euclidean-isometry-, scale-, shift-, column- and row-permutation-invariant
    radial and 1-hop reversible-graph fingerprints (rounded to 9 decimals against 1-ULP drift)."""
    n = len(place)
    r2 = _squares(place)
    tr = float((count * r2).sum() / count.sum())
    r2n = r2 / tr if tr > 0.0 else np.zeros(n)
    w, col, ptr = contacts
    g = sparse.csr_matrix((w, col, ptr), shape=(n, n))
    deg = np.asarray(g.sum(axis=1)).ravel()
    inv_d = np.where(deg > 0.0, 1.0 / np.where(deg > 0.0, deg, 1.0), 0.0)
    nbr_r2 = (g @ r2n) * inv_d
    nbr_deg = (g @ deg) * inv_d
    nbr_cnt = (g @ count) * inv_d
    canon = np.lexsort((
        np.round(nbr_cnt, 6),
        np.round(nbr_deg, 9),
        np.round(nbr_r2, 9),
        np.round(deg, 9),
        count,
        np.round(r2n, 9),
    ))
    mixed = np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
        mixed = (mixed ^ (mixed >> np.uint64(shift))) * np.uint64(factor)
    order = np.argsort(mixed ^ (mixed >> np.uint64(31)), kind="stable")
    return np.sort(canon[order[::2]]), np.sort(canon[order[1::2]])


def _varies(square, terms):
    """Which eigenvalues of a matrix of inner products, each a sum of so many terms, are not zero."""
    return square > np.finfo(float).eps * terms * square[-1]


def _squares(rows):
    return np.einsum("ij,ij->i", rows, rows)


def _sums(label, rows):
    """Sums of the rows of every label."""
    order = np.argsort(label, kind="stable")
    return np.add.reduceat(rows[order], np.searchsorted(label[order], np.arange(label.max() + 1)), axis=0)


class Passage:
    """How much of the contacts between parts is passage, on the contacts in all directions."""

    def __init__(self, part, count, place, around, strides, leads):
        mean, mass, noise = around
        self.part, self.sums, self.leads = part.copy(), strides, leads
        self._k = int(part.max()) + 1
        self._lead = None
        member = sparse.csr_matrix((np.ones(len(part)), part, np.arange(len(part) + 1)))
        self.moments = [[member.T @ q for q in (own, own[:, None] * rows, own * (_squares(rows) - error))]
                        for own, rows, error in ((mass, mean, noise), (count, place, 0.0))]

    @property
    def lead(self):
        if self._lead is None:
            self._lead = self.leads(self.part, self._k)
        return self._lead

    def join(self, i, j):
        """Part j becomes one with part i."""
        self.sums[:, i] += self.sums[:, j]
        self.sums[:, :, i] += self.sums[:, :, j]
        self.sums[:, j] = self.sums[:, :, j] = 0.0
        for moment in (q for own in self.moments for q in own):
            moment[i] += moment[j]
        self.part[self.part == j] = i
        self._lead = None

    def _kept(self, i, j):
        """Share of the contacts between two parts that is passage."""
        weight, along, across, _ = self.sums[:, i, j]
        within, along_, across_, length = self.sums[:, i, i] + self.sums[:, j, j]
        if not weight > 0.0:
            return 1.0
        passed, stepped = (max(0.0, math.sqrt(max(0.0, q / weight)) - math.sqrt(max(0.0, own / within) if within > 0.0 else 0.0)) ** 2
                           for q, own in ((along, along_), (across, across_)))
        if not stepped > 0.0:
            return 1.0
        follows = max(0.0, along_ / length) if length > 0.0 else 0.0
        centre, spread = [], []
        for p in (i, j):
            centre.append([total[p] / own[p] for own, total, _ in self.moments])
            around, scatter = (square[p] / own[p] - c @ c for (own, _, square), c in zip(self.moments, centre[-1]))
            spread.append(max(0.0, around - follows * scatter))
        gap, rest = centre[0][0] - centre[1][0], 1.0 - math.sqrt(follows)
        once, twice = self.lead[:, i, j] / weight
        ordinary = across_ / within if within > 0.0 else 0.0
        whole = (rest * (rest - 2.0 * once) + twice) * (gap @ gap + sum(spread))
        steps = min(1.0, (across / weight - ordinary) / (whole - ordinary)) if whole > ordinary else 1.0
        return 1.0 - steps * stepped / (passed + stepped)

    def between(self, i, j):
        """Log share of the contacts between two parts."""
        kept = self._kept(i, j)
        return math.log(kept) if kept > 0.0 else -math.inf




class Group:
    """One group of a table, ready for a completed second look."""

    def __init__(self, place, count, pieces):
        self.count, self.pieces = np.asarray(count, dtype=float), np.asarray(pieces, dtype=np.int64)
        self.place = np.asarray(place, dtype=np.float64)
        if not self.place.flags.writeable:
            self.place = self.place.copy()
        self.place -= self.matmul(self.count, self.place) / self.count.sum()
        self._settled_done = False

    def _ensure_settled(self):
        if not self._settled_done:
            self._settled_done = True
            if self.pieces.max() > 0:
                self.pieces = self._settled(np.arange(len(self.count)), self.pieces)

    def _settled(self, ids, label):
        """The pieces after every site has moved to the one whose scatter it adds least to."""
        if hasattr(self, "settle"):
            return self.settle(self.place if len(ids) == len(self.place) else self.place[ids],
                               self.count if len(ids) == len(self.count) else self.count[ids], label)
        place, weight, at, best = self.place[ids], self.count[ids], np.arange(len(ids)), math.inf
        size, former = _squares(place), label
        while True:
            count = np.bincount(label, weights=weight)
            centre = _sums(label, place * weight[:, None]) / count[:, None]
            square = np.maximum(0.0, size[:, None] - 2.0 * self.matmul(place, centre.T) + _squares(centre))
            own, rest = square[at, label], count[label] - weight
            scatter = (weight * own).sum()
            if not scatter < best:
                return former
            best, former = scatter, label
            square *= count / (count + weight[:, None])
            square[at, label] = np.where(rest > 0.0, own * count[label] / np.where(rest > 0.0, rest, 1.0), 0.0)
            label = np.unique(square.argmin(axis=1), return_inverse=True)[1]

    def _span(self, ids, label):
        """Rows of every piece, the directions in which their centres lie, and every direction as a mix of centres."""
        count = np.bincount(label, weights=self.count[ids])
        total = _sums(label, self.place[ids] * self.count[ids, None])
        centre = total / count[:, None] - total.sum(axis=0) / count.sum()
        square, mix = self.eigh(self.matmul(centre, centre.T))
        kept = _varies(square, max(centre.shape))
        kept[0] = False
        mix = mix[:, kept] / np.sqrt(square[kept])
        return count, self.matmul(centre.T, mix), mix

    @cached_property
    def span(self):
        """Rows of the pieces, their span, and mixes of centres."""
        self._ensure_settled()
        return self._span(np.arange(len(self.place)), self.pieces)

    def worth(self):
        """Which directions, found in one half of the rows, hold the contacts of the other half together.

        They are those in which the pieces of the graph lie apart, and those with
        more variance than noise has. Either counts only if it holds up.
        """
        k_max = int(self.pieces.max())
        n_sites, d = self.place.shape
        rows = Principal(self.place, self.count, self.eigh, self.matmul)
        self._spikes = spiked_axes(rows)
        self._cand_modes = []
        if k_max == 0 and self._spikes is None:
            return False
        r = self.rank = rows.rank
        del rows
        if r <= 1:
            return False
        can_pieces = not (k_max >= r and self.span[1].shape[1] >= r)
        can_spikes = self._spikes is not None and self._spikes[1].shape[1] < r
        if not can_pieces and not can_spikes:
            return False
        first, second = _halves(self.place, self.count, self.contacts())
        if min(len(first), len(second)) < 2:
            return False
        halves = []
        for own in (first, second):
            label, count = self.walk(own), self.count[own]
            if d > n_sites:
                mu_h = self.matmul(count, self.place[own]) / count.sum()
                halves.append((label, count, own, mu_h, self.half))
            else:
                place = self.place[own] - self.matmul(count, self.place[own]) / count.sum()
                mean, mass, _ = self.half.surroundings(place)
                halves.append((label, count, place, mean, mass > 0.0))

        def score_wide(mode: str) -> float:
            gain, weight, least = [], [], 0.0
            for (label, count, own_a, mu_a, _), (_, there, own_b, mu_b, half_b) in (halves, halves[::-1]):
                if mode == "pieces":
                    if label.max() == 0:
                        continue
                    n_lbl = np.bincount(label, weights=count)
                    k_a = len(n_lbl)
                    axes = np.zeros((k_a, d), dtype=np.float64)
                    for c0 in range(0, d, 512):
                        sl = slice(c0, c0 + 512)
                        p_a = self.place[own_a, sl] - mu_a[sl]
                        axes[:, sl] = _sums(label, p_a * count[:, None]) / np.sqrt(n_lbl)[:, None]
                else:
                    found = spiked_axes(Principal(self.place[own_a], count, self.eigh, self.matmul))
                    if found is None:
                        continue
                    axes = found[0]
                    k_a = len(axes)
                nb = len(own_b)
                sq_rows = np.zeros(nb, dtype=np.float64)
                dot_rm = np.zeros(nb, dtype=np.float64)
                sq_mean = np.zeros(nb, dtype=np.float64)
                a_proj = np.zeros((nb, k_a), dtype=np.float64)
                b_proj = np.zeros((nb, k_a), dtype=np.float64)
                mass = None
                for c0 in range(0, d, 512):
                    sl = slice(c0, c0 + 512)
                    p_b = np.ascontiguousarray(self.place[own_b, sl] - mu_b[sl], dtype=np.float64)
                    m_b, mass_b, _ = half_b.surroundings(p_b)
                    if mass is None:
                        mass = mass_b
                    sq_rows += _squares(p_b)
                    dot_rm += np.einsum("ij,ij->i", p_b, m_b)
                    sq_mean += _squares(m_b)
                    ax_c = np.ascontiguousarray(axes[:, sl].T, dtype=np.float64)
                    a_proj += self.matmul(p_b, ax_c)
                    b_proj += self.matmul(m_b, ax_c)
                held = mass > 0.0
                if not held.any():
                    continue
                th = there[held]
                length = (th * sq_rows[held]).sum() / th.sum()
                if not (length > 0.0):
                    continue
                share = (th * dot_rm[held]).sum() / th.sum() / length
                rest = (th * np.maximum(0.0, sq_mean[held] - 2.0 * share * dot_rm[held] + (share * share) * sq_rows[held])).sum() / th.sum()
                square = self.matmul(axes, axes.T)
                unit = np.trace(square) * length / r
                if not (unit > 0.0):
                    continue
                a_h, b_h = a_proj[held], b_proj[held]
                gain.append((np.einsum("ij,ij->i", a_h, b_h) - share * _squares(a_h)) / unit)
                weight.append(th)
                least += th.sum() * (square * square).sum() * length / r * rest / r / unit ** 2
            if not gain:
                return 0.0
            gain_v, weight_v = np.concatenate(gain), np.concatenate(weight)
            n_tot = weight_v.sum()
            mean_v, units = (weight_v * gain_v).sum() / n_tot, n_tot * n_tot / (weight_v * weight_v).sum()
            if not (mean_v > 0.0 and units > 1.0):
                return 0.0
            spread = 2.0 * max((weight_v * (gain_v - mean_v) ** 2).sum(), least) / n_tot
            denom = spread * math.log(units)
            return float((mean_v * mean_v * units) / denom) if denom > 0.0 else (math.inf if mean_v > 0.0 else 0.0)

        def score_tall(mode: str) -> float:
            gain, weight, least = [], [], 0.0
            for (label, count, place, *_), (_, there, rows, mean, held) in (halves, halves[::-1]):
                if not held.any():
                    continue
                if mode == "pieces":
                    if label.max() == 0:
                        continue
                    n_l = np.bincount(label, weights=count)
                    axes = _sums(label, place * count[:, None]) / np.sqrt(n_l)[:, None]
                else:
                    found = spiked_axes(Principal(place, count, self.eigh, self.matmul))
                    if found is None:
                        continue
                    axes = found[0]
                th, rw, mn = there[held], rows[held], mean[held]
                length = (th * _squares(rw)).sum() / th.sum()
                if not (length > 0.0):
                    continue
                share = (th * np.einsum("ij,ij->i", rw, mn)).sum() / th.sum() / length
                rest = (th * _squares(mn - share * rw)).sum() / th.sum()
                a, b, square = self.matmul(rw, axes.T), self.matmul(mn, axes.T), self.matmul(axes, axes.T)
                unit = np.trace(square) * length / r
                if not (unit > 0.0):
                    continue
                gain.append((np.einsum("ij,ij->i", a, b) - share * _squares(a)) / unit)
                weight.append(th)
                least += th.sum() * (square * square).sum() * length / r * rest / r / unit ** 2
            if not gain:
                return 0.0
            gain_v, weight_v = np.concatenate(gain), np.concatenate(weight)
            n_tot = weight_v.sum()
            mean_v, units = (weight_v * gain_v).sum() / n_tot, n_tot * n_tot / (weight_v * weight_v).sum()
            if not (mean_v > 0.0 and units > 1.0):
                return 0.0
            spread = 2.0 * max((weight_v * (gain_v - mean_v) ** 2).sum(), least) / n_tot
            denom = spread * math.log(units)
            return float((mean_v * mean_v * units) / denom) if denom > 0.0 else (math.inf if mean_v > 0.0 else 0.0)

        scorer = score_wide if d > n_sites else score_tall
        scored = []
        if can_pieces:
            z2_p = scorer("pieces")
            if z2_p > 1.0:
                scored.append((z2_p, "pieces"))
        if can_spikes:
            z2_s = scorer("spikes")
            if z2_s > 1.0:
                scored.append((z2_s, "spikes"))
        scored.sort(key=lambda item: item[0], reverse=True)
        self._cand_modes = [m for _, m in scored]
        return len(self._cand_modes) > 0

    def _joined(self, label):
        """The same labels, each in one piece on the contacts in all directions."""
        n, k, (weight, col, ptr) = len(label), int(label.max()) + 1, self.contacts()
        row = np.repeat(np.arange(n), np.diff(ptr))
        own = label[row] == label[col]
        pieces, piece = connected_components(sparse.csr_matrix((own[own], (row[own], col[own])), (n, n)), directed=False)
        rows, held = np.bincount(piece, weights=self.count), np.empty(pieces, np.int64)
        held[piece] = label
        order = np.lexsort((-rows, held))
        largest = order[np.searchsorted(held[order], np.arange(k))]
        fixed, label = np.isin(piece, largest), label.copy()
        contacts = sparse.csr_matrix((weight, col, ptr), (n, n))
        while not fixed.all():
            here, loose = np.flatnonzero(fixed), np.flatnonzero(~fixed)
            lead = (contacts[loose] @ sparse.csr_matrix((np.ones(len(here)), (here, label[here])), (n, k))).toarray()
            found = lead.max(axis=1) > 0.0
            if not found.any():
                break
            label[loose[found]] = lead[found].argmax(axis=1)
            fixed[loose[found]] = True
        return label

    def parts(self):
        """What the completed view shows, its connected parts in all directions, and passage."""
        modes = getattr(self, "_cand_modes", None)
        if modes is None:
            modes = ["pieces"] if self.pieces.max() > 0 else []
        if not modes:
            return None
        around = mean, mass, _ = self.around(self.place)
        own = np.einsum("ij,ij->i", self.place, self.place - mean)
        for mode in modes:
            if mode == "pieces":
                if self.pieces.max() == 0:
                    continue
                count, axes, mix = self.span
                if self.pieces.max() == 0 or axes.shape[1] == 0 or axes.shape[1] >= self.place.shape[1]:
                    continue
                shift = own[:, None] * (mix[self.pieces] / count[self.pieces][:, None])
            else:
                spikes = getattr(self, "_spikes", None)
                if spikes is None:
                    continue
                _, axes, w_tot = spikes
                if axes.shape[1] == 0 or axes.shape[1] >= self.rank:
                    continue
                mu_all = self.matmul(self.count, self.place) / w_tot
                xc_all = self.place - mu_all
                proj_sp = self.matmul(xc_all, axes)
                shift = (self.count[:, None] / w_tot) * proj_sp
            shown = np.unique(self.see(axes, shift), return_inverse=True)[1]
            if shown.max() == 0:
                continue
            part = self._joined(shown)
            return shown, part, Passage(part, self.count, self.place, around, self.strides(self.place, mean, mass, part), self.leads)
        return None


class Table:
    """Some rows, the sites that stand for them, their contacts, and the looks at their groups."""

    def together(self, work, jobs):
        return [work(*job) for job in jobs]

    def part(self, sites, proposal, merges):
        (origin, unit, mean), (here, size, shift) = self.frame, self.top
        n, scale = len(self.owner), unit / size
        error = scale * scale * self.square / (n * (n - 1.0)) if n > 1 else 0.0
        return Part(sites, 0, n, (mean * unit + (origin - here)) / size - shift, error, proposal, merges)

    def _one(self, ids, rows):
        with self.open(ids, rows, own=False) as table:
            _, proposal, label, tested, merges, _ = table.merge()
            return (None, label, tested) if label.max() > 0 else (table.part(ids, proposal, merges), None, tested)

    def _settle(self, z):
        jobs = self.split(z, None, None)
        paths, parts, tested = [(g,) for g in range(len(jobs))], {}, 0
        while jobs:
            more = []
            for path, job, (part, label, pairs) in zip(paths, jobs, self.together(self._one, jobs)):
                tested += pairs
                if part is None:
                    more += [((*path, g), piece) for g, piece in enumerate(self.split(label, *job))]
                else:
                    part.home = path[0]
                    parts[path] = part
            paths, jobs = [path for path, _ in more], [job for _, job in more]
        return [parts[path] for path in sorted(parts)], tested

    def _first(self):
        n = len(self.count)
        self.pieces, proposal, z, tested, merges, reach = self.merge()
        if z.max() == 0:
            return [self.part(np.arange(n), proposal, merges)], tested
        parts, more = self._settle(z)
        into, joins = level(parts, *self.touching(name(parts, n)), reach * (self.frame[1] / self.top[1]) ** 2)
        return unite(parts, into, joins, n), tested + more

    def leaves(self, others=(), seen=False):
        """Completed-view top-down decomposition: full-D first look + completed view (KCSODG, zero-P)."""
        if not seen and len(self.count) > 2:
            groups, tested = self._first()
            first, self.shown = name(groups, len(self.count)), len(groups)
            self.pieces = np.unique(self.pieces, return_inverse=True)[1]
            skip_whole = False
            if len(groups) == 1 and self.pieces.max() > 0:
                near0 = grain(groups[0], others)
                if near0 is not None:
                    k_p = int(self.pieces.max()) + 1
                    if len(set(meet(self._tell(self.pieces, None), [near0] * k_p, None)[0])) == 1:
                        skip_whole = True
            label = self._whole() if (len(groups) == 1 and not skip_whole) else None
            if label is not None:
                k, n = int(label.max()) + 1, len(groups)
                table = np.bincount(label.astype(np.int64) * n + first, weights=self.count, minlength=k * n).reshape(k, n)
                home, told = table.argmax(axis=1), tell(groups)
                near = [grain(group, (*others, (told, g))) for g, group in enumerate(groups)]
                links = [{j for j in range(k) if j != i and home[j] == home[i] and near[home[i]] is not None} for i in range(k)]
                into = meet(self._tell(label, None), [near[h] or 0.0 for h in home], links)[0]
                label = np.unique(into, return_inverse=True)[1][label]
            if label is not None and label.max() > first.max():
                told = self._tell(label, None)
                jobs = [(*job, (*others, (told, g)), False) for g, job in enumerate(self.split(label, None, None))]
                found = self.together(self._alone, jobs)
                near = [grain(SimpleNamespace(count=told[0][g], centre=told[1][g], error=told[2][g]), (*others, (told, g))) for g in range(len(jobs))]
                return [(leaves, r) for (leaves, _), r in zip(found, near)], tested + sum(more for _, more in found)
            if len(groups) == 1:
                return [(groups, None)], tested
            told = tell(groups)
            near = [grain(group, (*others, (told, g))) for g, group in enumerate(groups)]
            jobs = [(*job, (*others, (told, g)), False) for g, job in enumerate(self.split(first, None, None))]
            found = self.together(self._alone, jobs)
            return [(leaves, r) for (leaves, _), r in zip(found, near)], tested + sum(more for _, more in found)
        groups, tested = self._first()
        self.shown = len(groups)
        return [([group], None) for group in groups], tested

    def named(self, others, reach, n):
        """Labels, proposals and merges of the sites, and the number of tests.

        ``others`` lists the groups that this one was found among when they
        shared a table, and ``reach`` is the squared distance up to which that
        table took two parts of this group for one. The group now shows more
        detail, but its borders get names on the scale of that table. Groups
        that all directions show need the distance ``reach``. What only few
        directions show needs what ``grain`` asks for next to the others.
        """
        families, tested = self.leaves(others)
        if not others:
            return *assemble(*names(families), n), tested
        if self.shown == 1:
            leaves = [leaf for own, _ in families for leaf in own]
            return *assemble(*names([(leaves, grain(whole(leaves), others))]), n), tested
        families = [(own, None if len(own) == 1 else max(near or 0.0, grain(whole(own), others) or 0.0)) for own, near in families]
        groups = unite(*names(families), n)
        for group in groups:
            group.home = 0
        return *assemble(groups, *level(groups, *self.touching(name(groups, n)), [reach]), n), tested

    def _whole(self):
        """The parts of this table that a completed view of all of it shows, or None."""
        if len(self.count) <= 2:
            return None
        group = self.view(None, None)
        # Exact same boolean condition (`worth()` AND `merged.max() > 0`), evaluated BEFORE expensive
        # `parts()` / `see()` / `table.merge()` so non-worthy groups skip view construction completely!
        if not group.worth():
            return None
        parts = group.parts()
        if parts is None:
            return None
        shown, part, passage = parts
        with self.open(None, None, own=False) as table:
            merged = table.merge(part, passage)[2]
        into = np.empty(int(part.max()) + 1, np.int64)
        into[part] = merged
        merged = into
        if merged.max() == 0:
            return None
        return np.unique(merged[shown], return_inverse=True)[1]

    def _tell(self, label, ids):
        return elsewhere(label, self.count if ids is None else self.count[ids], self.where(ids), None)

    def _apart(self, label, ids, rows, others, seen):
        told = self._tell(label, ids)
        jobs = [(*job, (*others, (told, g)), seen[g]) for g, job in enumerate(self.split(label, ids, rows))]
        found = self.together(self._alone, jobs)
        return [leaf for leaves, _ in found for leaf in leaves], sum(tested for _, tested in found)

    def _alone(self, ids, rows, others, seen):
        with self.open(ids, rows, own=True) as table:
            piece = table.fallen()
            if piece.max() == 0:
                families, tested = table.leaves(others, seen)
                leaves = [leaf for own, _ in families for leaf in own]
                for leaf in leaves:
                    leaf.sites = ids[leaf.sites]
                return leaves, tested
        return self._apart(piece, ids, rows, others, np.full(piece.max() + 1, seen))
