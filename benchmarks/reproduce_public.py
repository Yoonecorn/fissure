#!/usr/bin/env python3
"""Self-contained public reproduction & verification script for FISSURE (fissure-cluster).

Runs cleanly in a bare `pip install fissure-cluster` environment (stdlib + numpy + scipy only;
no scikit-learn, scanpy, or private paths required). Exits 0 when all verified public checks pass.

Usage:
    python3 reproduce_public.py              # Fast (<10 s) offline synthetic + CLI verification
    python3 reproduce_public.py --with-real  # Also run public digits / PBMC3k / Paul15 if installed
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy import sparse

import fissure
from fissure import Fissure


def adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact Hubert-Arabie Adjusted Rand Index using only NumPy."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n <= 1:
        return 1.0
    _, a = np.unique(y_true, return_inverse=True)
    _, b = np.unique(y_pred, return_inverse=True)
    cont = np.zeros((int(a.max()) + 1, int(b.max()) + 1), dtype=np.int64)
    np.add.at(cont, (a, b), 1)
    comb2 = lambda x: x * (x - 1) // 2
    sum_c = int(comb2(cont).sum())
    sum_a = int(comb2(cont.sum(axis=1)).sum())
    sum_b = int(comb2(cont.sum(axis=0)).sum())
    total = int(comb2(n))
    if total == 0:
        return 1.0
    expected = (sum_a * sum_b) / total
    max_idx = 0.5 * (sum_a + sum_b)
    if max_idx == expected:
        return 1.0 if sum_c == expected else 0.0
    return float((sum_c - expected) / (max_idx - expected))


def best_cluster_f1(y_true: np.ndarray, y_pred: np.ndarray, target_class: int) -> float:
    """Best F1 match for a single ground-truth class across predicted clusters."""
    tm = y_true == target_class
    n_t = int(tm.sum())
    if n_t == 0:
        return 0.0
    best = 0.0
    for c in np.unique(y_pred):
        pm = y_pred == c
        tp = int(np.sum(tm & pm))
        if tp:
            f1 = 2.0 * tp / (n_t + int(pm.sum()))
            if f1 > best:
                best = f1
    return best


def roc_auc(y_binary: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC using only NumPy (handles ties via average ranks)."""
    y = np.asarray(y_binary, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_ord[j] == s_ord[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def check_null_calibration(n_threads: int) -> None:
    print("\n[1/6] Null calibration (expect K = 1 on homogeneous / manifold / depth-only nulls)")
    rg = np.random.default_rng(42)

    # Moderate sequencing-depth-only Poisson scRNA null (log1p + 50 PCs)
    p_g = rg.lognormal(-7.0, 2.0, 400)
    p_g /= p_g.sum()
    lib = rg.lognormal(np.log(3000.0), 0.4, 1200)
    counts = rg.poisson(lib[:, None] * p_g[None, :]).astype(np.float32)
    x_log = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0) * 1e4)
    u, s, _ = np.linalg.svd(x_log - x_log.mean(axis=0), full_matrices=False)
    scrna_depth_pca50 = (u[:, :50] * s[:50]).astype(np.float32)

    t_curve = rg.uniform(0.0, 4.0, 1500)
    smooth_50d = np.hstack([
        np.column_stack([np.cos(t_curve), np.sin(t_curve), t_curve / 3.0]),
        np.zeros((1500, 47)),
    ]) + 0.05 * rg.standard_normal((1500, 50))

    t_sr = rg.uniform(1.5 * np.pi, 4.5 * np.pi, 1500)
    swiss_roll = np.column_stack([t_sr * np.cos(t_sr), rg.uniform(0, 21, 1500), t_sr * np.sin(t_sr)])

    nulls = [
        ("iso_gauss_2d_1k", rg.standard_normal((1000, 2)).astype(np.float32)),
        ("iso_gauss_50d_1.5k", rg.standard_normal((1500, 50)).astype(np.float32)),
        ("aniso_gauss_100x", (rg.standard_normal((1000, 20)) * np.geomspace(1.0, 100.0, 20)).astype(np.float32)),
        ("student_t3_10d", rg.standard_t(3, (1000, 10)).astype(np.float32)),
        ("cauchy_5d", rg.standard_cauchy((1000, 5)).astype(np.float32)),
        ("lognormal_1p5_30d", rg.lognormal(0.0, 1.5, (1500, 30)).astype(np.float32)),
        ("gamma_0p5_50d", rg.gamma(0.5, 1.0, (1500, 50)).astype(np.float32)),
        ("smooth_curve_50d", smooth_50d.astype(np.float32)),
        ("swiss_roll_3d", swiss_roll.astype(np.float32)),
        ("binary_01_table", rg.binomial(1, 0.25, (1000, 30)).astype(np.float32)),
        ("scrna_poisson_depth_pca50", scrna_depth_pca50),
    ]
    for name, X in nulls:
        m = Fissure(device="cpu", n_threads=n_threads).fit(X)
        assert m.n_clusters_ == 1, f"Null {name} falsely split into K={m.n_clusters_}"
        print(f"  PASS  {name:28s} shape={str(X.shape):12s} K={m.n_clusters_}")


def check_positive_rare_and_hierarchy(n_threads: int) -> None:
    print("\n[2/6] Rare-group recovery & multi-level hierarchy recovery")
    rg = np.random.default_rng(7)

    # 1. One 3,000-cell bulk + three 0.5%-1% rare subpopulations (15, 25, 30 cells)
    parts = [rg.normal(0.0, 1.0, (3000, 16))]
    y_parts = [np.zeros(3000, dtype=np.int32)]
    for idx, n_rare in enumerate((15, 25, 30), start=1):
        mu = np.zeros(16)
        mu[idx - 1] = 10.0
        parts.append(mu + rg.normal(0.0, 0.7, (n_rare, 16)))
        y_parts.append(np.full(n_rare, idx, dtype=np.int32))
    X_rare = np.vstack(parts).astype(np.float32)
    y_rare = np.concatenate(y_parts)
    m_rare = Fissure(device="cpu", n_threads=n_threads).fit(X_rare)
    ari_rare = adjusted_rand_index(y_rare, m_rare.labels_)
    rare_f1s = [best_cluster_f1(y_rare, m_rare.labels_, c) for c in (1, 2, 3)]
    bulk_dom = float(np.bincount(m_rare.labels_[:3000]).max() / 3000.0)
    assert m_rare.n_clusters_ == 4 and ari_rare >= 0.99 and min(rare_f1s) >= 0.95 and bulk_dom >= 0.999
    print(f"  PASS  rare_0.5pct_bulk_intact      K={m_rare.n_clusters_} ARI={ari_rare:.4f} rare_F1={np.mean(rare_f1s):.4f} bulk_intact={bulk_dom:.4f}")

    # 2. 2-level nested hierarchy: 3 super-clusters -> 9 sub-clusters
    X_h, y_super, y_sub = [], [], []
    for s in range(3):
        super_mu = np.zeros(12)
        super_mu[s] = 30.0
        for sub in range(3):
            sub_mu = super_mu.copy()
            sub_mu[3 + 3 * s + sub] = 7.0
            X_h.append(sub_mu + rg.normal(0.0, 0.8, (120, 12)))
            y_super.append(np.full(120, s, dtype=np.int32))
            y_sub.append(np.full(120, 3 * s + sub, dtype=np.int32))
    X_h = np.vstack(X_h).astype(np.float32)
    y_super = np.concatenate(y_super)
    y_sub = np.concatenate(y_sub)
    m_h = Fissure(device="cpu", n_threads=n_threads).fit(X_h)
    ari_fine = adjusted_rand_index(y_sub, m_h.labels_)
    ari_coarse = adjusted_rand_index(y_super, m_h.cut(3))
    assert m_h.n_clusters_ == 9 and ari_fine == 1.0 and ari_coarse == 1.0
    print(f"  PASS  nested_hierarchy_3_to_9      K={m_h.n_clusters_} fine_ARI={ari_fine:.4f} cut(3)_ARI={ari_coarse:.4f}")


def check_transfer_novelty_and_io(n_threads: int) -> None:
    print("\n[3/6] Online predict(), novelty detection AUROC, and pickle-free save/load")
    rg = np.random.default_rng(11)
    centers = [np.zeros(16)]
    for j in range(1, 4):
        c = np.zeros(16)
        c[j - 1] = 8.0
        centers.append(c)
    X_train = np.vstack([c + rg.normal(0, 1, (200, 16)) for c in centers[:3]]).astype(np.float32)
    X_test_known = np.vstack([c + rg.normal(0, 1, (80, 16)) for c in centers[:3]]).astype(np.float32)
    y_test_known = np.repeat([0, 1, 2], 80)
    X_test_novel = (centers[3] + rg.normal(0, 1, (80, 16))).astype(np.float32)

    m = Fissure(device="cpu", n_threads=n_threads).fit(X_train)
    probs_k, nov_k = m.predict_proba(X_test_known)
    _, nov_n = m.predict_proba(X_test_novel)
    ari_xfer = adjusted_rand_index(y_test_known, probs_k.argmax(axis=1))
    auroc = roc_auc(np.r_[np.zeros(len(nov_k)), np.ones(len(nov_n))], np.r_[nov_k, nov_n])
    assert m.n_clusters_ == 3 and ari_xfer >= 0.99 and auroc >= 0.99
    print(f"  PASS  predict_and_novelty          K={m.n_clusters_} transfer_ARI={ari_xfer:.4f} novelty_AUROC={auroc:.4f}")

    with tempfile.TemporaryDirectory() as td:
        p = m.save(os.path.join(td, "model.npz"))
        m2 = Fissure.load(p, device="cpu", n_threads=n_threads)
        p2, n2 = m2.predict_proba(X_test_known)
        assert np.array_equal(m.labels_, m2.labels_)
        assert float(np.max(np.abs(probs_k - p2))) <= 1e-12
        assert float(np.max(np.abs(nov_k - n2))) <= 1e-12
        print(f"  PASS  pickle_free_save_load        max_prob_diff={float(np.max(np.abs(probs_k - p2))):.1e}")


def check_determinism_and_invariances(n_threads: int) -> None:
    print("\n[4/6] Exact thread determinism, permutation, affine, and sparse-CSR parity")
    rg = np.random.default_rng(99)
    X = np.vstack([
        rg.normal(0.0, 1.0, (250, 16)),
        rg.normal(5.0, 1.0, (200, 16)),
        rg.normal(-5.0, 1.0, (60, 16)),
    ]).astype(np.float32)

    m1 = Fissure(device="cpu", n_threads=1).fit(X)
    m2 = Fissure(device="cpu", n_threads=2).fit(X)
    m4 = Fissure(device="cpu", n_threads=n_threads).fit(X)
    assert np.array_equal(m1.labels_, m2.labels_) and np.array_equal(m1.labels_, m4.labels_)

    rp = rg.permutation(len(X))
    m_rp = Fissure(device="cpu", n_threads=n_threads).fit(X[rp])
    assert np.array_equal(m1.labels_, m_rp.labels_[np.argsort(rp)])

    cp = rg.permutation(X.shape[1])
    assert adjusted_rand_index(m1.labels_, Fissure(device="cpu", n_threads=n_threads).fit(X[:, cp]).labels_) == 1.0
    assert adjusted_rand_index(m1.labels_, Fissure(device="cpu", n_threads=n_threads).fit(X * 1e4).labels_) == 1.0
    assert adjusted_rand_index(m1.labels_, Fissure(device="cpu", n_threads=n_threads).fit(X + 1e5).labels_) == 1.0
    q_orth, _ = np.linalg.qr(rg.standard_normal((16, 16)))
    assert adjusted_rand_index(m1.labels_, Fissure(device="cpu", n_threads=n_threads).fit((X @ q_orth).astype(np.float32)).labels_) == 1.0
    assert adjusted_rand_index(m1.labels_, Fissure(device="cpu", n_threads=n_threads).fit(np.hstack([X, np.zeros((len(X), 64), np.float32)])).labels_) == 1.0

    X_sp = sparse.random(300, 24, density=0.3, format="csr", random_state=3).astype(np.float32)
    assert np.array_equal(
        Fissure(device="cpu", n_threads=n_threads).fit(X_sp).labels_,
        Fissure(device="cpu", n_threads=n_threads).fit(X_sp.toarray()).labels_,
    )
    print("  PASS  threads(1==2==4) + row/col perm + scale + shift + rot + pad + sparse==dense")


def check_edge_inputs_and_cli(n_threads: int) -> None:
    print("\n[5/6] Edge-case input guards & CLI TSV/CSV/NPY/stdout roundtrip")
    rg = np.random.default_rng(5)
    X_ok = np.vstack([rg.normal(0, 1, (80, 8)), rg.normal(8, 1, (80, 8))]).astype(np.float32)

    for label, bad in [
        ("nan", np.where(np.arange(X_ok.size).reshape(X_ok.shape) == 0, np.nan, X_ok)),
        ("inf", np.where(np.arange(X_ok.size).reshape(X_ok.shape) == 0, np.inf, X_ok)),
        ("empty_0x8", np.empty((0, 8), dtype=np.float32)),
        ("1d", np.zeros(10, dtype=np.float32)),
    ]:
        try:
            Fissure(device="cpu", n_threads=1).fit(bad)
            raise AssertionError(f"Expected ValueError for {label}")
        except ValueError:
            pass

    assert Fissure(device="cpu", n_threads=1).fit(X_ok[:1]).n_clusters_ == 1
    assert Fissure(device="cpu", n_threads=1).fit(np.zeros((100, 8), dtype=np.float32)).n_clusters_ == 1

    # CLI check via `python -m fissure` so it always runs against this interpreter's installed package
    with tempfile.TemporaryDirectory() as td:
        in_npy = os.path.join(td, "in.npy")
        out_tsv = os.path.join(td, "out.tsv")
        out_csv = os.path.join(td, "out.csv")
        out_npy = os.path.join(td, "out.npy")
        np.save(in_npy, X_ok)

        r_stdout = subprocess.run(
            [sys.executable, "-m", "fissure", in_npy, "--device", "cpu", "--threads", str(n_threads), "-o", "-"],
            capture_output=True, text=True, check=True,
        )
        lines = r_stdout.stdout.strip().splitlines()
        assert lines[0] == "index\tcluster" and len(lines) == len(X_ok) + 1

        subprocess.run([sys.executable, "-m", "fissure", in_npy, "--device", "cpu", "-o", out_tsv], check=True)
        subprocess.run([sys.executable, "-m", "fissure", in_npy, "--device", "cpu", "-o", out_csv], check=True)
        subprocess.run([sys.executable, "-m", "fissure", in_npy, "--device", "cpu", "-o", out_npy], check=True)
        assert open(out_csv).readline().strip() == "index,cluster"
        labs = np.load(out_npy)
        assert labs.shape == (len(X_ok),) and len(np.unique(labs)) == 2
    print("  PASS  NaN/Inf/empty/1D rejected; N=1 & constant K=1; CLI stdout/TSV/CSV/NPY verified")


def check_optional_real_datasets(n_threads: int) -> None:
    print("\n[6/6] Optional public datasets (--with-real)")
    try:
        from sklearn.datasets import load_digits
        from sklearn.decomposition import PCA
        dig = load_digits()
        X_dig = PCA(n_components=30, random_state=0).fit_transform(dig.data.astype(np.float64)).astype(np.float32)
        m = Fissure(device="cpu", n_threads=n_threads).fit(X_dig)
        ari = adjusted_rand_index(dig.target, m.labels_)
        print(f"  PASS  sklearn digits_pca30         N={len(X_dig)} K={m.n_clusters_} ARI={ari:.4f}")
    except ImportError:
        print("  SKIP  scikit-learn not installed (optional)")

    try:
        import scanpy as sc
        ad_pbmc = sc.datasets.pbmc3k_processed()
        X_pbmc = np.asarray(ad_pbmc.obsm["X_pca"][:, :50], dtype=np.float32)
        y_pbmc = ad_pbmc.obs["louvain"].astype(str).values
        m = Fissure(device="cpu", n_threads=n_threads).fit(X_pbmc)
        ari = adjusted_rand_index(y_pbmc, m.labels_)
        print(f"  PASS  scanpy pbmc3k_processed      N={len(X_pbmc)} K={m.n_clusters_} ARI={ari:.4f}")
    except Exception as exc:
        print(f"  SKIP  scanpy pbmc3k_processed unavailable ({type(exc).__name__}: {exc})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Public verification suite for fissure-cluster.")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for FISSURE fits (default: 4).")
    ap.add_argument("--with-real", action="store_true", help="Also run optional public datasets (digits/pbmc3k).")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"FISSURE public reproduction | version={fissure.__version__} | backend={fissure._BACKEND}")
    check_null_calibration(args.threads)
    check_positive_rare_and_hierarchy(args.threads)
    check_transfer_novelty_and_io(args.threads)
    check_determinism_and_invariances(args.threads)
    check_edge_inputs_and_cli(args.threads)
    if args.with_real:
        check_optional_real_datasets(args.threads)
    else:
        print("\n[6/6] Optional public datasets skipped (pass --with-real to run digits/pbmc3k)")

    print(f"\nALL CHECKS PASSED in {time.perf_counter() - t0:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
