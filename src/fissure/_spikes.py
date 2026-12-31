"""Directions in which rows vary more than noise alone would let them.

The variances of pure noise along the principal axes follow the law of
Marchenko and Pastur. Axes beyond its edge carry something else. As noise also
turns an axis and lengthens it, each is shrunk to the part that is expected to
be real (Baik, Ben Arous and Peche; Gavish and Donoho).
"""

from __future__ import annotations

import math

import numpy as np

_EPS = float(np.finfo(np.float64).eps)
_TINY = float(np.finfo(np.float64).tiny)
_TAYLOR = math.sqrt(math.sqrt(_EPS))
_SLAB = 512


def _mp_cdf_theta(theta: float, gamma: float) -> float:
    """Exact cancellation-free closed-form Marchenko-Pastur CDF at x(theta) = 1 + g - 2*sqrt(g)*cos(theta)."""
    r = math.sqrt(gamma)
    s = math.sin(theta)
    c = math.cos(theta)
    denom = 1.0 - r * c
    u = (r * s) / denom
    if abs(u) < _TAYLOR:
        u2 = u * u
        u_minus_atan = (u * u2) / 3.0 - (u * u2 * u2) / 5.0
    else:
        u_minus_atan = u - math.atan(u)
    num = gamma * (theta + math.atan(u) - (s * c) / denom) + u_minus_atan
    return num / (math.pi * gamma)


def mp_median(gamma: float) -> float:
    """Exact median of the Marchenko-Pastur law on [(1 - sqrt(g))^2, (1 + sqrt(g))^2] for 0 < g <= 1."""
    g = min(1.0, max(_EPS, float(gamma)))
    lo_t = 0.0
    hi_t = math.pi
    while hi_t - lo_t > _EPS * math.pi:
        mid_t = 0.5 * (lo_t + hi_t)
        if _mp_cdf_theta(mid_t, g) < 0.5:
            lo_t = mid_t
        else:
            hi_t = mid_t
    th = 0.5 * (lo_t + hi_t)
    return 1.0 + g - 2.0 * math.sqrt(g) * math.cos(th)


class Principal:
    """The principal axes of weighted rows: from the products of the columns, or of the rows where there are fewer of those."""

    def __init__(self, place: np.ndarray, weight: np.ndarray, eigh, matmul):
        self.weight, self.matmul = weight, matmul
        self.total = float(weight.sum())
        self.root = np.sqrt(weight / self.total)
        self.rows = place - matmul(weight, place) / self.total
        n, d = place.shape
        self.wide = d > n
        if self.wide:
            gram = np.zeros((n, n), dtype=np.float64)
            for c0 in range(0, d, _SLAB):
                sl = np.ascontiguousarray(self.rows[:, c0 : c0 + _SLAB] * self.root[:, None], dtype=np.float64)
                gram += matmul(sl, sl.T)
        else:
            x_w = self.rows * self.root[:, None]
            gram = matmul(x_w.T, x_w)
        self.square, self.vectors = eigh(gram)
        # An eigenvalue is a sum of so many products, each rounded.
        self.varies = self.square > max(n, d) * _EPS * float(self.square[-1])
        self.rank = int(np.count_nonzero(self.varies))


def spiked_axes(rows: Principal):
    """Axes beyond the edge of the noise, weighted by what is real in them, or None without such an axis.

    The level of the noise is that of the median variance among the axes that
    are not beyond its edge, found by repetition (Kritchman and Nadler). Rows
    count for as many as their weights are worth, along every axis on its own:
    a few far rows cannot make an axis. Returns the axes at their real length,
    the unit axes times their weights, and the sum of the row weights.
    """
    xc, weight, sw, w_sum, evals, r_loc, matmul_fn = rows.rows, rows.weight, rows.root, rows.total, rows.square, rows.rank, rows.matmul
    n_s, d = xc.shape
    wr2 = weight * np.einsum("ij,ij->i", xc, xc)
    s_w2r4 = float((wr2 * wr2).sum())
    if r_loc <= 2 or not s_w2r4 > 0.0:
        return None
    n_eff = float(wr2.sum()) ** 2 / s_w2r4
    if n_eff <= r_loc:
        return None

    idx_pos = np.flatnonzero(rows.varies)
    ev = evals[idx_pos]

    q = 0
    while r_loc - q >= 2:
        b_cnt = r_loc - q
        if n_eff <= b_cnt:
            break
        gamma_b = b_cnt / n_eff
        med = float(np.median(ev[:b_cnt]))
        if not (med > 0.0):
            return None
        s2 = med / mp_median(gamma_b)
        lam_plus = s2 * ((1.0 + math.sqrt(gamma_b)) ** 2)
        q_new = int(np.count_nonzero(ev > lam_plus))
        if q_new <= q:
            q = q_new
            break
        q = q_new

    if q <= 0 or r_loc - q < 2:
        return None
    b_cnt = r_loc - q
    if n_eff <= b_cnt:
        return None
    gamma_b = b_cnt / n_eff
    s2 = float(np.median(ev[:b_cnt])) / mp_median(gamma_b)
    if not (s2 > 0.0):
        return None
    lam_plus = s2 * ((1.0 + math.sqrt(gamma_b)) ** 2)
    sp_local = np.flatnonzero(ev > lam_plus)
    if not len(sp_local) or len(sp_local) >= r_loc:
        return None

    orig_idx = idx_pos[sp_local]
    ev_sp = evals[orig_idx]
    if not rows.wide:
        v_sp = rows.vectors[:, orig_idx]
        z_all = matmul_fn(xc, v_sp)
    else:
        u_sp = rows.vectors[:, orig_idx]
        su_sp = sw[:, None] * u_sp
        v_sp = np.empty((d, len(orig_idx)), dtype=np.float64)
        for c0 in range(0, d, _SLAB):
            sl = np.ascontiguousarray(xc[:, c0 : c0 + _SLAB], dtype=np.float64)
            v_sp[c0 : c0 + _SLAB] = matmul_fn(sl.T, su_sp)
        v_sp /= np.sqrt(np.maximum(ev_sp, _TINY))[None, :]
        z_all = np.zeros((n_s, len(orig_idx)), dtype=np.float64)
        pos_w = sw > 0.0
        z_all[pos_w] = (u_sp[pos_w] / sw[pos_w, None]) * np.sqrt(np.maximum(ev_sp, 0.0))[None, :]

    keep_cols = []
    scales = []
    excess = []
    for j_col in range(v_sp.shape[1]):
        z = z_all[:, j_col]
        wz2 = weight * (z * z)
        s_wz2 = float(wz2.sum())
        s_w2z4 = float((wz2 * wz2).sum())
        n_dir = (s_wz2 * s_wz2) / s_w2z4 if s_w2z4 > 0.0 else 0.0
        inv_ndir = 3.0 / max(n_dir, _TINY)
        gamma_a = min(1.0, max(gamma_b, inv_ndir))
        edge_a = (1.0 + math.sqrt(gamma_a)) ** 2
        t_lam = ev_sp[j_col] / s2
        if t_lam <= edge_a:
            continue
        disc = max(0.0, (t_lam + 1.0 - gamma_a) ** 2 - 4.0 * t_lam)
        ell = 0.5 * ((t_lam + 1.0 - gamma_a) + math.sqrt(disc)) - 1.0
        gd = max(0.0, (ell - gamma_a / max(ell, _TINY)) / t_lam)
        sc = math.sqrt(gd)
        if sc > 0.0:
            keep_cols.append(j_col)
            scales.append(sc)
            excess.append(max(0.0, (t_lam - 1.0) * s2))

    if not keep_cols:
        return None
    v_keep = v_sp[:, keep_cols]
    view_scale = np.asarray(scales, dtype=np.float64)
    excess = np.asarray(excess, dtype=np.float64)
    for j_col in range(v_keep.shape[1]):
        z = z_all[:, keep_cols[j_col]]
        m3 = float((weight * (z ** 3)).sum())
        if m3 < 0.0 or (m3 == 0.0 and float((weight * np.abs(z) * z).sum()) < 0.0):
            v_keep[:, j_col] = -v_keep[:, j_col]

    v_weighted = v_keep * view_scale[None, :]
    w_axes = (v_keep * (np.sqrt(excess) * view_scale)[None, :]).T
    return w_axes, v_weighted, w_sum
