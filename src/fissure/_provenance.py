"""Reactive Merkle stack provenance (schema_version='1', < 5 ms, permutation-invariant, HDF5/h5ad-safe)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

import numpy as np

from . import _BACKEND, __version__

if _BACKEND == "native":
    from ._native import _native as _nat
else:
    _nat = None

_SEED = np.uint64(0x243F6A8885A308D3)
_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_UPSTREAM_KEYS = ("intaglio", "meniscus", "scansion", "ventris", "vernier", "weft")


def _splitmix64_np(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _row_hash_python(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact bit-for-bit Pure-Python mirror of csrc/provenance.hpp::row_multiset_hash."""
    arr = np.ascontiguousarray(x)
    n = int(arr.shape[0])
    d = int(arr.shape[1]) if arr.ndim == 2 else 0
    if n == 0:
        return np.empty(0, dtype=np.uint64), np.zeros(3, dtype=np.uint64)
    if arr.dtype == np.float32:
        u32 = arr.view(np.uint32)
        u32 = np.where(u32 == np.uint32(0x80000000), np.uint32(0), u32)
        is_nan = ((u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & ((u32 & np.uint32(0x007FFFFF)) != np.uint32(0))
        u32 = np.where(is_nan, np.uint32(0x7FC00000), u32)
        u = u32.astype(np.uint64)
    else:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        u = arr.view(np.uint64)
        u = np.where(u == np.uint64(0x8000000000000000), np.uint64(0), u)
        is_nan = ((u & np.uint64(0x7FF0000000000000)) == np.uint64(0x7FF0000000000000)) & ((u & np.uint64(0x000FFFFFFFFFFFFF)) != np.uint64(0))
        u = np.where(is_nan, np.uint64(0x7FF8000000000000), u)
    row_h = np.full(n, _SEED, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(d):
            salt = np.uint64(j + 1) * _GAMMA
            row_h = _splitmix64_np(row_h ^ (u[:, j] + salt))
        row_h2 = _splitmix64_np(row_h + _GAMMA)
        s1 = np.sum(row_h, dtype=np.uint64)
        s2 = np.sum(row_h2, dtype=np.uint64)
        x1 = np.bitwise_xor.reduce(row_h)
    return row_h, np.array([s1, s2, x1], dtype=np.uint64)


def _row_hash_matrix(mat: Any) -> tuple[Optional[np.ndarray], Optional[str], str]:
    """Compute (per_row_hashes, input_sha256, input_mode) without pulling backed HDF5/Zarr into RAM."""
    if isinstance(mat, np.ndarray):
        if mat.ndim != 2:
            return None, None, "unsupported_ndim"
        arr = np.ascontiguousarray(mat)
        if arr.dtype != np.float32:
            arr = np.ascontiguousarray(arr, dtype=np.float64)
        if _nat is not None:
            row_h, agg = _nat.row_hash(arr)
        else:
            row_h, agg = _row_hash_python(arr)
        n, d = arr.shape
        dtype_tag = "float32" if arr.dtype == np.float32 else "float64"
        dig = hashlib.sha256(
            f"dense:{n}:{d}:{dtype_tag}:{int(agg[0]):016x}:{int(agg[1]):016x}:{int(agg[2]):016x}".encode("ascii")
        ).hexdigest()
        return row_h, dig, "in_memory"
    from scipy import sparse as _sp
    if _sp.issparse(mat):
        csr = mat.tocsr()
        n, d = csr.shape
        # Chunk-wise dense hashing so sparse in-memory matrices stay O(chunk * d) and match dense exactly!
        chunk = max(1, min(n, (4 * 1024 * 1024) // max(1, d * 8)))
        row_h = np.empty(n, dtype=np.uint64)
        s1 = np.uint64(0); s2 = np.uint64(0); x1 = np.uint64(0)
        dtype_out = np.float32 if csr.dtype == np.float32 else np.float64
        dtype_tag = "float32" if dtype_out == np.float32 else "float64"
        with np.errstate(over="ignore"):
            for start in range(0, n, chunk):
                stop = min(n, start + chunk)
                sub = csr[start:stop].toarray().astype(dtype_out, copy=False)
                rh, agg = _nat.row_hash(sub) if _nat is not None else _row_hash_python(sub)
                row_h[start:stop] = rh
                s1 = np.uint64(s1 + agg[0])
                s2 = np.uint64(s2 + agg[1])
                x1 = np.uint64(x1 ^ agg[2])
        dig = hashlib.sha256(
            f"dense:{n}:{d}:{dtype_tag}:{int(s1):016x}:{int(s2):016x}:{int(x1):016x}".encode("ascii")
        ).hexdigest()
        return row_h, dig, "in_memory_sparse"
    if hasattr(mat, "to_numpy"):
        return _row_hash_matrix(mat.to_numpy())
    # Backed HDF5/Zarr dataset: never pull into RAM.
    return None, None, "backed_skipped"


def _upstream_provenance_sha256(adata: Any) -> str:
    """Deterministically chain upstream provenance_sha256 from adata.uns when present."""
    uns = getattr(adata, "uns", None)
    if uns is None:
        return ""
    direct = uns.get("provenance_sha256")
    if isinstance(direct, str) and direct:
        return direct
    found = []
    for tool in _UPSTREAM_KEYS:
        entry = uns.get(tool)
        if isinstance(entry, dict):
            h = entry.get("provenance_sha256")
            if isinstance(h, str) and h:
                found.append((tool, h))
    if not found:
        return ""
    if len(found) == 1:
        return found[0][1]
    blob = json.dumps(found, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _clusters_sha256(labels: np.ndarray, row_h: Optional[np.ndarray]) -> str:
    """Partition-ID-invariant AND row-order-invariant SHA-256 of the clustering result."""
    lbl = np.asarray(labels, dtype=np.int64)
    n = len(lbl)
    if n == 0:
        return hashlib.sha256(b"empty:0").hexdigest()
    uniq, inv, counts = np.unique(lbl, return_inverse=True, return_counts=True)
    if row_h is None:
        sizes = sorted(int(c) for c in counts)
        return hashlib.sha256(f"sizes:{n}:{sizes}".encode("ascii")).hexdigest()
    k = len(uniq)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(k))
    rh_ord = row_h[order]
    with np.errstate(over="ignore"):
        rh2_ord = _splitmix64_np(rh_ord + _GAMMA)
        cs1 = np.add.reduceat(rh_ord, starts)
        cs2 = np.add.reduceat(rh2_ord, starts)
        cx1 = np.bitwise_xor.reduceat(rh_ord, starts)
    # Sort cluster tuples lexicographically so arbitrary cluster ID renumbering leaves the hash bit-identical!
    sig = sorted((int(counts[c]), int(cs1[c]), int(cs2[c]), int(cx1[c])) for c in range(k))
    parts = [f"{n}:{k}"] + [f"{sz}:{a:016x}:{b:016x}:{c:016x}" for sz, a, b, c in sig]
    return hashlib.sha256("|".join(parts).encode("ascii")).hexdigest()


def build_provenance(adata: Any, mat: Any, labels: np.ndarray, params: dict) -> dict[str, str]:
    """Build strictly HDF5/h5ad-serializable schema_version='1' reactive Merkle provenance dict."""
    upstream = _upstream_provenance_sha256(adata)
    if bool(getattr(adata, "isbacked", False)) and not isinstance(mat, np.ndarray) and not hasattr(mat, "tocsr"):
        row_h, input_sha, mode = None, "", "backed_skipped"
    else:
        row_h, input_sha, mode = _row_hash_matrix(mat)
        input_sha = input_sha or ""
    clusters_sha = _clusters_sha256(labels, row_h)
    canonical = {
        "schema_version": "1",
        "tool": "fissure-cluster",
        "tool_version": str(__version__),
        "upstream_provenance_sha256": upstream,
        "input_mode": mode,
        "params": {str(k): str(v) for k, v in sorted(params.items())},
        "input_sha256": input_sha,
        "clusters_sha256": clusters_sha,
    }
    prov_sha = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "schema_version": "1",
        "tool": "fissure-cluster",
        "tool_version": str(__version__),
        "upstream_provenance_sha256": upstream,
        "input_mode": mode,
        "input_sha256": input_sha,
        "clusters_sha256": clusters_sha,
        "provenance_sha256": prov_sha,
    }
