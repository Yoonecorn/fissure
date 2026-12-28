"""Permanent tests for TD-269 reactive Merkle stack provenance and defensive empty-label ballot guard."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

import fissure
from fissure import Fissure, __version__
from fissure._provenance import _clusters_sha256, _row_hash_python, build_provenance
import fissure.tl as ftl


class _MockAnnData:
    """Minimal AnnData-compatible container so provenance tests run even without anndata installed."""

    def __init__(self, X, uns=None, isbacked=False):
        self.X = X
        self.obsm = {}
        self.layers = {}
        self.obs = {}
        self.uns = {} if uns is None else dict(uns)
        self.raw = None
        self.n_obs = int(X.shape[0]) if hasattr(X, "shape") else 0
        self.isbacked = isbacked


def test_v0230_merkle_provenance_invariances_sensitivity_and_parity():
    """Verify row-perm invariance, cluster-renumbering invariance, 1-ULP sensitivity, sparse (CSR & COO) parity, and 1t==4t==Python parity."""
    rng = np.random.default_rng(2201)
    X = rng.standard_normal((1200, 32)).astype(np.float32)
    X[5, 3] = np.float32(-0.0)  # negative zero must canonicalize to +0.0

    if fissure._BACKEND == "native":
        from fissure._native import _native as N

        # 1. Native == Pure-Python bit-exact parity (float32 AND float64)
        for dt in (np.float32, np.float64):
            Xa = X.astype(dt)
            rh_nat, agg_nat = N.row_hash(Xa)
            rh_py, agg_py = _row_hash_python(Xa)
            assert np.array_equal(rh_nat, rh_py)
            assert np.array_equal(agg_nat, agg_py)

        # 2. 1t == 4t thread determinism
        old_t = os.environ.get("FISSURE_NUM_THREADS")
        try:
            os.environ["FISSURE_NUM_THREADS"] = "1"
            rh_1, agg_1 = N.row_hash(X)
            os.environ["FISSURE_NUM_THREADS"] = "4"
            rh_4, agg_4 = N.row_hash(X)
        finally:
            if old_t is None: os.environ.pop("FISSURE_NUM_THREADS", None)
            else: os.environ["FISSURE_NUM_THREADS"] = old_t
        assert np.array_equal(rh_1, rh_4) and np.array_equal(agg_1, agg_4)

    # Sparse COO & CSR == dense bit-exact parity
    from scipy import sparse as sp
    Xs = (rng.random((200, 24)) < 0.2).astype(np.float32)
    lbl_s = np.arange(200, dtype=np.int32) % 3
    p_den = build_provenance(_MockAnnData(Xs), Xs, lbl_s, {"use_rep": "X"})
    p_csr = build_provenance(_MockAnnData(sp.csr_matrix(Xs)), sp.csr_matrix(Xs), lbl_s, {"use_rep": "X"})
    p_coo = build_provenance(_MockAnnData(sp.coo_matrix(Xs)), sp.coo_matrix(Xs), lbl_s, {"use_rep": "X"})
    assert p_csr["input_mode"] == "in_memory_sparse" and p_csr["input_sha256"] == p_den["input_sha256"]
    assert p_coo["input_mode"] == "in_memory_sparse" and p_coo["input_sha256"] == p_den["input_sha256"]
    for mk in (sp.csc_matrix, sp.lil_matrix, sp.csr_array, sp.coo_array):
        pm = build_provenance(_MockAnnData(mk(Xs)), mk(Xs), lbl_s, {"use_rep": "X"})
        assert pm["input_mode"] == "in_memory_sparse" and pm["input_sha256"] == p_den["input_sha256"]

    # 3. Row-permutation invariance & cluster-ID renumbering invariance
    y = np.repeat(np.arange(4, dtype=np.int32), 300)
    a0 = _MockAnnData(X)
    p0 = build_provenance(a0, X, y, {"device": "cpu", "use_rep": "X"})

    perm = rng.permutation(len(X))
    Xp = np.ascontiguousarray(X[perm])
    yp = y[perm]
    # Also permute cluster IDs (0->3, 1->0, 2->1, 3->2)!
    remap = np.array([3, 0, 1, 2], dtype=np.int32)
    p_perm = build_provenance(_MockAnnData(Xp), Xp, remap[yp], {"device": "cpu", "use_rep": "X"})
    assert p0["input_sha256"] == p_perm["input_sha256"]
    assert p0["clusters_sha256"] == p_perm["clusters_sha256"]
    assert p0["provenance_sha256"] == p_perm["provenance_sha256"]

    # 4. 1-ULP single-entry sensitivity
    Xf = X.copy()
    Xf[777, 19] = np.nextafter(Xf[777, 19], np.float32(np.inf))
    pf = build_provenance(_MockAnnData(Xf), Xf, y, {"device": "cpu", "use_rep": "X"})
    assert pf["input_sha256"] != p0["input_sha256"]
    assert pf["provenance_sha256"] != p0["provenance_sha256"]

    # 5. Sparse CSR == Dense bit-exact parity
    from scipy import sparse
    Xsp = sparse.csr_matrix(X)
    psp = build_provenance(_MockAnnData(Xsp), Xsp, y, {"device": "cpu", "use_rep": "X"})
    assert psp["input_sha256"] == p0["input_sha256"]
    assert psp["clusters_sha256"] == p0["clusters_sha256"]

    # 6. Upstream Merkle chaining (VERNIER -> FISSURE)
    up_sha = "a" * 64
    a_up = _MockAnnData(X, uns={"vernier": {"provenance_sha256": up_sha}})
    p_up = build_provenance(a_up, X, y, {"device": "cpu", "use_rep": "X"})
    assert p_up["upstream_provenance_sha256"] == up_sha
    assert p_up["provenance_sha256"] != p0["provenance_sha256"]
    assert p_up["schema_version"] == "1"
    assert p_up["tool"] == "fissure-cluster"
    assert p_up["tool_version"] == str(__version__)

    # 7. Backed HDF5/Zarr zero-load skip
    class _BackedMatrix:
        shape = (100, 10)
        def __array__(self, *args, **kwargs):
            raise AssertionError("Backed matrix must never be materialized into RAM!")
    bm = _BackedMatrix()
    a_bk = _MockAnnData(bm, isbacked=True)
    p_bk = build_provenance(a_bk, bm, np.zeros(100, dtype=np.int32), {"device": "cpu", "use_rep": "X"})
    assert p_bk["input_mode"] == "backed_skipped"
    assert p_bk["input_sha256"] == ""
    assert len(p_bk["provenance_sha256"]) == 64

    # 8. End-to-end tl.fissure() integration on _MockAnnData (and h5ad round-trip if anndata installed!)
    X2 = np.vstack([rng.standard_normal((120, 10)), rng.standard_normal((120, 10)) + 8.0]).astype(np.float32)
    ad_mock = _MockAnnData(X2, uns={"meniscus": {"provenance_sha256": "b" * 64}})
    ftl.fissure(ad_mock, device="cpu")
    assert ad_mock.uns["fissure"]["provenance"]["upstream_provenance_sha256"] == "b" * 64
    assert ad_mock.uns["fissure"]["provenance_sha256"] == ad_mock.uns["fissure"]["provenance"]["provenance_sha256"]
    assert len(ad_mock.uns["fissure"]["provenance_sha256"]) == 64


def test_v0230_merkle_provenance_h5ad_roundtrip(tmp_path):
    """Verify HDF5/h5ad write/read round-trip of provenance fields when anndata is installed."""
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(2202)
    X = np.vstack([rng.standard_normal((100, 10)), rng.standard_normal((100, 10)) + 8.0]).astype(np.float32)
    a = ad.AnnData(X)
    a.uns["vernier"] = {"provenance_sha256": "c" * 64}
    ftl.fissure(a, device="cpu")
    p = tmp_path / "prov_test.h5ad"
    a.write_h5ad(p)
    b = ad.read_h5ad(p)
    assert b.uns["fissure"]["provenance_sha256"] == a.uns["fissure"]["provenance_sha256"]
    assert b.uns["fissure"]["provenance"]["upstream_provenance_sha256"] == "c" * 64


def test_v0230_tl_integer_lil_counts_no_warning():
    """Integer lil_matrix and lil_array count layers must not emit spurious non-integer warnings."""
    import warnings
    from scipy import sparse as sp
    from fissure.tl import _row_sums_if_integer_counts

    rng = np.random.default_rng(11)
    raw = rng.poisson(2.0, size=(32, 12)).astype(np.int32)
    for cls in (sp.lil_matrix, sp.lil_array):
        mat = cls(raw)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            vals, bad = _row_sums_if_integer_counts(mat)
        assert not bad, f"{cls.__name__} falsely flagged as non-integer"
        assert vals is not None and np.allclose(vals, raw.sum(axis=1))
        assert len(rec) == 0
