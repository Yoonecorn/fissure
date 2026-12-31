"""How often a table without groups is split: the runs behind panel B of Figure 1.

    python benchmarks/false_splits.py --data-dir counts --out false_splits.jsonl [--shard 0/60]

The count tables (``pure_*.npz`` and ``zheng2017_pbmc68k.npz`` of Zheng et al. 2017, ``zeisel2015_cortex.npz``
of Zeisel et al. 2015) hold a cell-by-gene matrix as ``counts_data``, ``counts_indices``, ``counts_indptr``
and ``counts_shape``. Every other table is made here. Needs scanpy. Without ``--data-dir`` only the
tables that need no counts are run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

BLOOD = ("pure_cd19_b", "pure_cd4_t", "pure_cd56_nk", "pure_jurkat")
SKEWED = {
    "gamma 0.25": lambda r, s: r.gamma(0.25, 1.0, s), "gamma 0.4": lambda r, s: r.gamma(0.4, 1.0, s), "weibull 0.6": lambda r, s: r.weibull(0.6, s),
    "weibull 0.8": lambda r, s: r.weibull(0.8, s), "exponential": lambda r, s: r.exponential(1.0, s), "log-normal 1.0": lambda r, s: r.lognormal(0.0, 1.0, s),
    "pareto 3": lambda r, s: r.pareto(3.0, s), "chi-square 1": lambda r, s: r.chisquare(1.0, s), "student t 3.5": lambda r, s: r.standard_t(3.5, s),
}


def cases() -> list[tuple]:
    """(set, everything that determines the table)"""
    out = [("monocytes " + view, s) for s in range(30) for view in ("log", "log scaled", "raw", "on/off")]
    out += [("other blood", name, s, view) for name in BLOOD for s in range(30) for view in ("log", "log scaled")]
    out += [("pearson blood", name, part, s) for name in ("pure_cd14_mono", *BLOOD) for part in (1.0, 0.5) for s in range(6)]
    out += [(f"pearson 10k, genes in {least} cells", name, s, least) for least in (3, 50) for name in ("zheng2017_pbmc68k", "zeisel2015_cortex") for s in range(30)]
    out += [("categorical columns", n, m, c, s) for n in (2000, 5000) for m in (2, 3, 4) for c in (6, 12) for s in range(12)]
    out += [("categorical columns, second set", n, m, c, s) for n in (2000, 5000) for m in (2, 3, 4, 6) for c in (4, 6, 12) for s in range(6)]
    out += [("one categorical column", n, 1, c, s) for n in (2000, 5000, 20000) for c in (20, 50, 100, 200) for s in range(6)]
    out += [("fixed number of ones", n, k, d, s) for n in (2000, 4000, 8000) for k in (3, 4, 5, 6) for d in (24, 30, 40, 50, 60, 100) for s in range(6)]
    out += [("shuffled " + name, name, n, s) for name in ("zheng2017_pbmc68k", "zeisel2015_cortex") for n in (5000, 10000, 35000) for s in range(5)]
    out += [("shuffled in place", "zeisel2015_cortex", s) for s in range(15)]
    out += [("skewed", name, n, 81000 + 17 * (3 * i + j)) for i, name in enumerate(SKEWED) for j, n in enumerate((70000, 150000, 400000))]
    return out


def counts(folder: Path, name: str) -> sparse.csr_matrix:
    z = np.load(folder / f"{name}.npz", allow_pickle=True)
    return sparse.csr_matrix((z["counts_data"], z["counts_indices"], z["counts_indptr"]), shape=tuple(z["counts_shape"])).astype(np.float32)


def same_profile(C: sparse.csr_matrix, rng, cells: int | None = None, part: float = 1.0) -> sparse.csr_matrix:
    """Cells of one expression profile that differ only in depth, which is that of the real cells or a part of it."""
    depth = np.asarray(C.sum(axis=1), float).ravel() * part
    gene = np.asarray(C.sum(axis=0), float).ravel()
    depth = depth if cells is None else rng.choice(depth, cells)
    return sparse.vstack([sparse.csr_matrix(rng.poisson(d[:, None] * (gene / gene.sum())[None]).astype(np.float32)) for d in np.array_split(depth, 1 + len(depth) // 2000)], format="csr")


def components(C: sparse.csr_matrix, view: str, least: int = 3) -> np.ndarray:
    import anndata
    import scanpy as sc

    a = anndata.AnnData(C.copy())
    if view == "raw" or view == "on/off":
        if view == "on/off":
            a.X.data[:] = 1.0
        sc.pp.filter_genes(a, min_cells=3)
    elif view == "pearson":
        sc.pp.filter_genes(a, min_cells=least)
        sc.experimental.pp.highly_variable_genes(a, n_top_genes=min(2000, a.n_vars))
        a = a[:, a.var["highly_variable"]].copy()
        sc.experimental.pp.normalize_pearson_residuals(a)
    else:
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        sc.pp.highly_variable_genes(a, n_top_genes=min(2000, a.n_vars))
        a = a[:, a.var["highly_variable"]].copy()
        if view == "log scaled":
            sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=50, random_state=0)
    return a.obsm["X_pca"]


def table(case: tuple, folder: Path | None) -> np.ndarray:
    kind, *key = case
    if kind.startswith("monocytes"):
        return components(same_profile(counts(folder, "pure_cd14_mono"), np.random.default_rng(92000 + key[0])), kind.split(" ", 1)[1])
    if kind == "other blood":
        return components(same_profile(counts(folder, key[0]), np.random.default_rng(93000 + 1000 * BLOOD.index(key[0]) + key[1])), key[2])
    if kind == "pearson blood":
        return components(same_profile(counts(folder, key[0]), np.random.default_rng(8100000 + key[2]), part=key[1]), "pearson")
    if kind.startswith("pearson 10k"):
        return components(same_profile(counts(folder, key[0]), np.random.default_rng(97000 + key[1]), 10000), "pearson", key[2])
    if kind == "shuffled in place":
        C = counts(folder, key[0]).tocsc()
        C.sort_indices()
        rng = np.random.default_rng(760000 + key[1])
        for a, b in zip(C.indptr[:-1], C.indptr[1:]):
            C.indices[a:b] = rng.choice(C.shape[0], b - a, replace=False)
        C.has_sorted_indices = False
        return components(sparse.csr_matrix(C), "log")
    if kind.startswith("shuffled"):  # every gene drawn on its own from the values it has in real cells
        C = counts(folder, key[0])
        C = C[:, np.argsort(np.asarray(C.sum(axis=0)).ravel())[::-1][:2000]].toarray()
        rng = np.random.default_rng(56000 + key[1] + key[2] + (0 if "zeisel" in key[0] else 300000))
        X = np.take_along_axis(C, rng.integers(0, len(C), (key[1], C.shape[1])), axis=0)
        X = np.log1p(X * (1e4 / np.maximum(X.sum(axis=1, keepdims=True), 1.0))).astype(np.float64)
        X -= X.mean(axis=0)
        _, vector = np.linalg.eigh(X.T @ X)
        return X @ vector[:, :-51:-1]
    if kind == "skewed":
        return SKEWED[key[0]](np.random.default_rng(key[2]), (key[1], 50))
    n, k, d, seed = key
    rng = np.random.default_rng([seed, n, k, d])
    if kind == "fixed number of ones":
        X = np.zeros((n, d))
        np.put_along_axis(X, rng.random((n, d)).argpartition(k, axis=1)[:, :k], 1.0, axis=1)
        return X
    return np.concatenate([np.eye(d)[rng.integers(d, size=n)] for _ in range(k)], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="", help="only sets whose name starts with this")
    ap.add_argument("--shard", default="0/1", help="part/parts, to spread the runs over machines")
    args = ap.parse_args()
    from fissure import Fissure, __version__

    part, parts = map(int, args.shard.split("/"))
    todo = [c for c in cases() if c[0].startswith(args.only)]
    todo = [c for c in todo if args.data_dir or c[0] in ("skewed", "fixed number of ones") or "categorical" in c[0]]
    with open(args.out, "a", encoding="utf-8") as out:
        for case in todo[part::parts]:
            X = np.ascontiguousarray(table(case, args.data_dir), np.float32)
            labels = Fissure("cpu").fit(X).labels_
            out.write(json.dumps({"version": __version__, "set": case[0], "case": case[1:], "K": int(labels.max()) + 1, "sizes": np.sort(np.bincount(labels))[::-1][:6].tolist()}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
