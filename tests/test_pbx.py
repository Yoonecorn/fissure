"""Self-contained tests for zero-dependency native .pbx (PBX1 v1) ingestion in FISSURE."""

from __future__ import annotations

import base64
import functools
import http.server
import json
import os
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import fissure
from fissure import Fissure, PbxError, PbxReader, is_pbx_source, read_pbx
from fissure._pbx import CODEC_DEFLATE, CODEC_NONE, ESCAPE, HEADER, HEADER_LENGTH, MAGIC, VERSION


def _shuffle(arr: np.ndarray) -> bytes:
    b = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return b.tobytes()
    return np.ascontiguousarray(b.reshape(-1, w).T).tobytes()


def _encode_shard(mat_csr_or_csc, *, index_width: int = 2) -> tuple[bytes, int]:
    """Encode a CSR (rows=cells) or CSC (cols=genes via T) sparse matrix into PBX1 shard format."""
    csr = sparse.csr_matrix(mat_csr_or_csc, dtype=np.float32)
    csr.sort_indices()
    rows = csr.shape[0]
    sizes = np.diff(csr.indptr).astype("<u4")
    idx_dt = np.dtype("<u2") if index_width == 2 else np.dtype("<u4")
    idx_u = csr.indices.astype(idx_dt)
    gaps = np.empty(csr.nnz, dtype=idx_dt)
    if csr.nnz > 0:
        gaps[0] = idx_u[0]
        if csr.nnz > 1:
            gaps[1:] = idx_u[1:] - idx_u[:-1]
    vals = csr.data.astype("<f4")
    # Put small integers 1..10 in dictionary, rest as escapes (code 255)
    codes = np.full(csr.nnz, ESCAPE, dtype=np.uint8)
    is_small = (vals >= 1.0) & (vals <= 10.0) & (vals == np.trunc(vals))
    codes[is_small] = vals[is_small].astype(np.uint8) - 1
    escapes = vals[~is_small]
    raw = _shuffle(sizes) + _shuffle(gaps) + codes.tobytes() + _shuffle(escapes)
    return raw, int(csr.nnz)


def _deflate_raw(raw: bytes) -> bytes:
    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return co.compress(raw) + co.flush()


def write_synthetic_pbx(
    path: Path,
    counts: sparse.csr_matrix,
    *,
    latent: np.ndarray | None = None,
    barcodes: list[str] | None = None,
    gene_names: list[str] | None = None,
    cell_types: list[str] | None = None,
    include_held_back: bool = False,
) -> Path:
    """Write a spec-compliant PBX1 v1 file with CRC-32 checksums and deflate-raw shards."""
    csr = sparse.csr_matrix(counts, dtype=np.float32)
    n_cells, n_genes = csr.shape
    barcodes = barcodes or [f"CELL_{i:04d}" for i in range(n_cells)]
    gene_names = gene_names or [f"GENE_{j:04d}" for j in range(n_genes)]

    blocks_meta = []
    payload = bytearray()

    def add_block(name: str, arrays_spec: list[tuple[str, str, list[int], bytes, str | None]], *, extra: dict | None = None):
        while len(payload) % 8:
            payload.append(0)
        off = len(payload)
        raw_buf = bytearray()
        arr_metas = []
        for aname, adtype, ashape, abytes, afil in arrays_spec:
            meta = {"name": aname, "dtype": adtype, "shape": ashape, "filter": afil or "none", "at": len(raw_buf), "bytes": len(abytes)}
            arr_metas.append(meta)
            raw_buf.extend(abytes)
        packed = _deflate_raw(bytes(raw_buf))
        crc = zlib.crc32(packed) & 0xFFFFFFFF
        payload.extend(packed)
        bmeta = {
            "name": name, "type": "column", "codec": CODEC_DEFLATE,
            "offset": off, "size": len(packed), "raw": len(raw_buf), "crc": crc, "arrays": arr_metas,
        }
        if extra:
            bmeta.update(extra)
        blocks_meta.append(bmeta)

    xy = np.zeros((n_cells, 2), dtype="<f4")
    add_block("cell/xy", [("xy", "f32", [n_cells, 2], _shuffle(xy), "shuffle")])
    bc_bytes = "\n".join(barcodes).encode("utf-8")
    add_block("cell/barcode", [("barcode", "utf8", [n_cells], bc_bytes, None)])
    tot = np.asarray(csr.sum(axis=1), dtype="<f4").ravel()
    add_block("cell/total_counts", [("total_counts", "f32", [n_cells], _shuffle(tot), "shuffle")])
    if cell_types is not None:
        cats = sorted(set(cell_types))
        cat_idx = {c: i for i, c in enumerate(cats)}
        codes = np.array([cat_idx[c] for c in cell_types], dtype=np.uint8)
        add_block("cell/cell_type", [("cell_type", "u8", [n_cells], codes.tobytes(), None)], extra={"categories": cats})
    if include_held_back:
        pt = np.linspace(0.0, 1.0, n_cells, dtype="<f4")
        add_block("cell/pseudotime", [("pseudotime", "f32", [n_cells], _shuffle(pt), "shuffle")], extra={"source": "rheon_v1"})

    gn_bytes = "\n".join(gene_names).encode("utf-8")
    add_block("gene/name", [("name", "utf8", [n_genes], gn_bytes, None)])

    flags = 0
    if latent is not None:
        flags |= 4
        lat32 = np.ascontiguousarray(latent, dtype="<f4")
        add_block("latent", [("latent", "f32", list(lat32.shape), _shuffle(lat32), "shuffle")])

    # Gene shards (deflate-raw) + cell chunks (deflate-raw so zero optional zstd dependency needed)
    def add_shards(mat, step: int, width: int):
        n_rows = mat.shape[0]
        starts = list(range(0, n_rows, step)) + [n_rows]
        offs, sizes, raws, vals, crcs = [], [], [], [], []
        for a, b in zip(starts[:-1], starts[1:]):
            while len(payload) % 8:
                payload.append(0)
            raw_s, nnz_s = _encode_shard(mat[a:b], index_width=width)
            packed = _deflate_raw(raw_s)
            offs.append(len(payload))
            sizes.append(len(packed))
            raws.append(len(raw_s))
            vals.append(nnz_s)
            crcs.append(zlib.crc32(packed) & 0xFFFFFFFF)
            payload.extend(packed)
        return {
            "codec": CODEC_DEFLATE, "index_width": width, "start": starts,
            "offset": offs, "size": sizes, "raw": raws, "values": vals, "crc": crcs,
        }

    genes_meta = add_shards(csr.T.tocsr(), step=max(1, n_genes // 2), width=2)
    cells_meta = add_shards(csr, step=max(1, n_cells // 2), width=2)
    lut = np.arange(1, 11, dtype="<f4")
    directory = {
        "format": "pbx",
        "version": VERSION,
        "meta": {"accession": "SYNTH_TEST", "species": "homo_sapiens", "modality": "rna", "flow": {"held_back": True}},
        "blocks": blocks_meta,
        "counts": {
            "dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
            "escape": ESCAPE,
            "genes": genes_meta,
            "cells": cells_meta,
        },
    }
    dir_raw = json.dumps(directory).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = HEADER_LENGTH
    pad = (8 - ((dir_offset + len(dir_packed)) % 8)) % 8
    data_offset = dir_offset + len(dir_packed) + pad
    file_length = data_offset + len(payload)
    front_length = min(file_length, data_offset + 1024)
    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, VERSION, HEADER_LENGTH, flags, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, front_length,
    )
    hdr_crc = zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF
    full = hdr_wo_crc + struct.pack("<I", hdr_crc) + dir_packed + (b"\x00" * pad) + bytes(payload)
    path.write_bytes(full)
    return path


def _make_clustered_data(seed: int = 42, n_per: int = 60, n_genes: int = 24, d_lat: int = 8):
    rng = np.random.default_rng(seed)
    X_lat = np.vstack([
        rng.normal(0.0, 0.4, (n_per, d_lat)),
        rng.normal(0.0, 0.4, (n_per, d_lat)) + np.eye(1, d_lat, 0) * 8.0,
        rng.normal(0.0, 0.4, (n_per, d_lat)) + np.eye(1, d_lat, 1) * 8.0,
    ]).astype(np.float32)
    y = np.repeat([0, 1, 2], n_per)
    # Integer sparse counts with clear 3-cluster block structure + escape values (>10)
    C = np.zeros((3 * n_per, n_genes), dtype=np.float32)
    for k in range(3):
        sl = slice(k * n_per, (k + 1) * n_per)
        C[sl, k * 8 : (k + 1) * 8] = rng.poisson(14.0, (n_per, 8)).astype(np.float32)
        C[sl, ((k + 1) % 3) * 8 : ((k + 1) % 3) * 8 + 2] = rng.poisson(0.5, (n_per, 2)).astype(np.float32)
    cell_types = [f"Type_{int(c)}" for c in y]
    return sparse.csr_matrix(C), X_lat, y, cell_types


def test_pbx_latent_and_counts_fit_predict_parity(tmp_path):
    C, X_lat, y, ctypes = _make_clustered_data(seed=7)
    p_lat = write_synthetic_pbx(tmp_path / "with_latent.pbx", C, latent=X_lat, cell_types=ctypes, include_held_back=True)
    p_cnt = write_synthetic_pbx(tmp_path / "counts_only.pbx", C, latent=None, cell_types=ctypes)

    assert is_pbx_source(p_lat)
    assert is_pbx_source(str(p_cnt))
    assert not is_pbx_source(X_lat)

    # Verify held-back rheon block & meta.flow stripped, cell/* metadata & gene fallback exact!
    d = read_pbx(p_lat)
    assert "flow" not in d["uns"]["pbx"]
    assert "pseudotime" not in d["obs"]
    assert list(d["obs"]["cell_type"][:3]) == ["Type_0", "Type_0", "Type_0"]
    assert np.array_equal(d["X"].toarray(), C.toarray())
    with PbxReader(p_lat) as r:
        assert np.array_equal(r.read_counts_csr(force_gene_fallback=True).toarray(), C.toarray())

    # 1. Latent-present .pbx: fit() / predict() / predict_proba() bit-exact vs raw X_lat!
    m_raw = Fissure("cpu").fit(X_lat)
    m_pbx = Fissure("cpu").fit(p_lat)
    assert m_pbx.n_clusters_ == 3
    assert np.array_equal(m_pbx.labels_, m_raw.labels_)
    assert np.array_equal(fissure.fissure(p_lat, device="cpu"), m_raw.labels_)
    assert np.array_equal(m_pbx.predict(p_lat), m_raw.predict(X_lat))
    pr_raw, nv_raw = m_raw.predict_proba(X_lat)
    pr_pbx, nv_pbx = m_pbx.predict_proba(p_lat)
    assert np.array_equal(pr_pbx, pr_raw)
    assert np.array_equal(nv_pbx, nv_raw)

    # 2. Counts-only CSR .pbx: fit() / predict() / predict_proba() bit-exact vs raw CSR C!
    mc_raw = Fissure("cpu").fit(C)
    mc_pbx = Fissure("cpu").fit(p_cnt)
    assert mc_pbx.n_clusters_ == 3
    assert np.array_equal(mc_pbx.labels_, mc_raw.labels_)
    assert np.array_equal(fissure.fissure(p_cnt, device="cpu"), mc_raw.labels_)
    assert np.array_equal(mc_pbx.predict(p_cnt), mc_raw.predict(C))
    prc_raw, nvc_raw = mc_raw.predict_proba(C)
    prc_pbx, nvc_pbx = mc_pbx.predict_proba(p_cnt)
    assert np.array_equal(prc_pbx, prc_raw)
    assert np.array_equal(nvc_pbx, nvc_raw)


def test_pbx_crc32_corruption_rejected(tmp_path):
    C, X_lat, _, _ = _make_clustered_data(seed=11, n_per=20)
    p = write_synthetic_pbx(tmp_path / "good.pbx", C, latent=X_lat)
    raw = bytearray(p.read_bytes())

    # Corrupt header byte -> PbxError
    bad_hdr = tmp_path / "bad_hdr.pbx"
    b1 = bytearray(raw); b1[12] ^= 0xFF
    bad_hdr.write_bytes(b1)
    with pytest.raises(PbxError, match="header CRC-32"):
        Fissure("cpu").fit(bad_hdr)

    # Corrupt directory byte -> PbxError
    bad_dir = tmp_path / "bad_dir.pbx"
    b2 = bytearray(raw); b2[HEADER_LENGTH + 2] ^= 0xFF
    bad_dir.write_bytes(b2)
    with pytest.raises(PbxError, match="directory CRC-32"):
        Fissure("cpu").fit(bad_dir)

    # Corrupt payload byte (last byte inside cell chunk) -> PbxError on counts read
    bad_blk = tmp_path / "bad_blk.pbx"
    b3 = bytearray(raw); b3[-1] ^= 0xFF
    bad_blk.write_bytes(b3)
    with pytest.raises(PbxError, match="CRC-32"):
        read_pbx(bad_blk)


def test_pbx_http_range_url_and_cli(tmp_path):
    C, X_lat, _, ctypes = _make_clustered_data(seed=19, n_per=40)
    p = write_synthetic_pbx(tmp_path / "remote.pbx", C, latent=X_lat, cell_types=ctypes)

    class _RangeHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            fp = tmp_path / self.path.lstrip("/")
            data = fp.read_bytes()
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                a_s, b_s = rng_hdr[6:].split("-", 1)
                a = int(a_s)
                b = min(len(data) - 1, int(b_s)) if b_s else len(data) - 1
                chunk = data[a : b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}/remote.pbx"
        assert is_pbx_source(url)
        m_loc = Fissure("cpu").fit(p)
        m_url = Fissure("cpu").fit(url)
        assert np.array_equal(m_url.labels_, m_loc.labels_)
        assert np.array_equal(m_url.predict(url), m_loc.predict(p))

        # CLI test on both local path and HTTP Range URL + --predict-ref!
        out_tsv = tmp_path / "labels.tsv"
        env = dict(os.environ, PYTHONPATH=str(Path(fissure.__file__).resolve().parent.parent))
        subprocess.run(
            [sys.executable, "-m", "fissure", url, "-o", str(out_tsv), "--device", "cpu"],
            check=True, env=env,
        )
        lines = out_tsv.read_text().strip().splitlines()
        assert lines[0] == "barcode\tcluster"
        assert len(lines) == 1 + X_lat.shape[0]
        cli_lbls = np.array([int(l.split("\t")[1]) for l in lines[1:]], dtype=np.int32)
        assert np.array_equal(cli_lbls, m_loc.labels_)

        out_pred = tmp_path / "pred.tsv"
        subprocess.run(
            [sys.executable, "-m", "fissure", str(p), "--predict-ref", str(p), "-o", str(out_pred), "--device", "cpu"],
            check=True, env=env,
        )
        plines = out_pred.read_text().strip().splitlines()
        assert plines[0] == "barcode\tcluster\tconfidence\tnovelty"
        assert len(plines) == 1 + X_lat.shape[0]
    finally:
        srv.shutdown()
        srv.server_close()


def test_pbx_tl_fissure_and_predict(tmp_path):
    pytest.importorskip("anndata")
    pytest.importorskip("pandas")
    C, X_lat, _, ctypes = _make_clustered_data(seed=23, n_per=40)
    p = write_synthetic_pbx(tmp_path / "tl_test.pbx", C, latent=X_lat, cell_types=ctypes)

    ad1 = fissure.tl.fissure(p, device="cpu")
    ad2 = fissure.tl.fissure(p, device="cpu")
    assert ad1 is not None
    assert ad1.uns["fissure"]["n_clusters"] == 3
    assert ad1.uns["fissure"]["params"]["use_rep"] == "X_latent"
    assert ad1.uns["fissure"]["provenance"]["input_sha256"] == ad2.uns["fissure"]["provenance"]["input_sha256"]
    assert ad1.uns["fissure"]["provenance_sha256"] == ad2.uns["fissure"]["provenance_sha256"]
    assert "cell_type" in ad1.obs.columns

    ad_pred = fissure.tl.predict(p, ad1, device="cpu")
    assert ad_pred is not None
    assert np.array_equal(ad_pred.obs["fissure"].cat.codes.to_numpy(), ad1.obs["fissure"].cat.codes.to_numpy())
    assert "fissure_confidence" in ad_pred.obs.columns
    assert "fissure_novelty" in ad_pred.obs.columns


def test_pbx_reader_passthrough_magic_and_rep_override(tmp_path):
    C, X_lat, _, ctypes = _make_clustered_data(seed=37, n_per=35)
    p = write_synthetic_pbx(tmp_path / "no_ext_pbx_blob", C, latent=X_lat, cell_types=ctypes)
    assert is_pbx_source(p)  # PBX1 magic bytes detected without .pbx extension

    with PbxReader(p) as r:
        m = Fissure("cpu").fit(r)
        assert m.n_clusters_ == 3
        # Reader remains open after fit() so caller can keep reading metadata/predictions!
        preds = m.predict(r)
        probs, nov = m.predict_proba(r)
        assert np.array_equal(preds, m.labels_)
        assert probs.shape == (X_lat.shape[0], 3)
        assert nov.shape == (X_lat.shape[0],)
        assert len(r.barcodes()) == X_lat.shape[0]

    # CLI --rep counts overrides latent and matches Fissure.fit(C)
    out_cnt = tmp_path / "cnt.tsv"
    env = dict(os.environ, PYTHONPATH=str(Path(fissure.__file__).resolve().parent.parent))
    subprocess.run(
        [sys.executable, "-m", "fissure", str(p), "--rep", "counts", "-o", str(out_cnt), "--device", "cpu"],
        check=True, env=env,
    )
    cli_cnt = np.array([int(l.split("\t")[1]) for l in out_cnt.read_text().strip().splitlines()[1:]], dtype=np.int32)
    assert np.array_equal(cli_cnt, Fissure("cpu").fit(C).labels_)


def test_pbx_td349_guards_svg_categories_nan_eof_and_alignment(tmp_path):
    """Verify all 5 TD-349 invariants: OOB/overflow PbxError, gene/svg categories, HTTP case + short-EOF, NaN preservation, and slice alignment."""
    from fissure._pbx import _decode_array, _decode_shard

    # 1. OOB / overflow PbxError guards in _decode_array & _decode_shard
    with pytest.raises(PbxError, match="out of bounds"):
        _decode_array(b"\x00" * 8, {"name": "bad", "dtype": "f32", "shape": [4], "at": 4, "bytes": 16})
    with pytest.raises(PbxError, match="Truncated PBX shard"):
        _decode_shard(b"\x00" * 4, rows=4, nnz=10, width=2, lut=np.zeros(256, np.float32))

    # 2. Missing == NaN preservation in float/proteomics counts (both cell chunks & deflate-raw gene shards)
    C, X_lat, _, ctypes = _make_clustered_data(seed=51, n_per=12, n_genes=24)
    C_nan = C.toarray().astype(np.float32)
    C_nan[0, 3] = np.nan
    C_nan[5, 11] = np.nan
    C_csr = sparse.csr_matrix(C_nan)
    p_nan = write_synthetic_pbx(tmp_path / "nan_prot.pbx", C_csr, latent=None, cell_types=ctypes)
    with PbxReader(p_nan) as r:
        m_cell = r.read_counts_csr(force_gene_fallback=False).toarray()
        m_gene = r.read_counts_csr(force_gene_fallback=True).toarray()
        assert np.isnan(m_cell[0, 3]) and np.isnan(m_cell[5, 11])
        assert np.isnan(m_gene[0, 3]) and np.isnan(m_gene[5, 11])
        # 5. Sliced cell-chunk alignment vs total_counts & barcodes
        tot = r.cell_column("total_counts")
        bcs = r.barcodes()
        seen = 0
        for a, b, indptr, indices, data in r.iter_cell_chunks():
            chunk_mat = sparse.csr_matrix((data, indices, indptr), shape=(b - a, r.n_genes)).toarray()
            assert len(bcs[a:b]) == b - a
            for loc in range(b - a):
                row_s = float(chunk_mat[loc].sum())
                if np.isnan(tot[a + loc]):
                    assert np.isnan(row_s)
                else:
                    assert np.isclose(row_s, float(tot[a + loc]), rtol=1e-5)
            seen += b - a
        assert seen == r.n_cells

    # 3. Short-EOF truncation raises PbxError + uppercase HTTP:// recognized
    assert is_pbx_source("HTTP://example.org/demo.PBX")
    assert is_pbx_source("HTTPS://example.org/demo.pbx?token=1")
    trunc = tmp_path / "truncated.pbx"
    raw_full = p_nan.read_bytes()
    trunc.write_bytes(raw_full[: len(raw_full) // 2])
    with pytest.raises(PbxError):
        read_pbx(trunc)

    # 4. gene/svg category codes mapped cleanly through block["categories"]
    p_svg = tmp_path / "with_svg.pbx"
    # Build minimal valid pbx with gene/svg categories block by extending write_synthetic_pbx
    raw_ok = bytearray(write_synthetic_pbx(tmp_path / "base_svg.pbx", C, latent=X_lat, cell_types=ctypes).read_bytes())
    with PbxReader(tmp_path / "base_svg.pbx") as r0:
        d_svg = dict(r0.directory)
        payload = bytearray(raw_ok[r0.data_offset :])
        while len(payload) % 8:
            payload.append(0)
        off = len(payload)
        qval = np.linspace(0.001, 0.5, r0.n_genes, dtype="<f8")
        cat_codes = (np.arange(r0.n_genes) % 3).astype(np.uint8)
        raw_blk = _shuffle(qval) + cat_codes.tobytes()
        packed = _deflate_raw(raw_blk)
        payload.extend(packed)
        cats = ["none", "spatial", "periodic"]
        d_svg["blocks"] = list(d_svg["blocks"]) + [{
            "name": "gene/svg", "type": "column", "codec": CODEC_DEFLATE,
            "offset": off, "size": len(packed), "raw": len(raw_blk),
            "crc": zlib.crc32(packed) & 0xFFFFFFFF, "categories": cats,
            "arrays": [
                {"name": "qval", "dtype": "f64", "shape": [r0.n_genes], "filter": "shuffle", "at": 0, "bytes": 8 * r0.n_genes},
                {"name": "category", "dtype": "u8", "shape": [r0.n_genes], "at": 8 * r0.n_genes, "bytes": r0.n_genes},
            ],
        }]
        dir_raw = json.dumps(d_svg).encode("utf-8")
        dir_packed = _deflate_raw(dir_raw)
        pad = (8 - ((HEADER_LENGTH + len(dir_packed)) % 8)) % 8
        data_offset = HEADER_LENGTH + len(dir_packed) + pad
        file_length = data_offset + len(payload)
        hdr_wo_crc = struct.pack(
            "<8sHHIQIIIIIIQI", MAGIC, VERSION, HEADER_LENGTH, r0.flags, r0.n_cells, r0.n_genes,
            HEADER_LENGTH, len(dir_packed), len(dir_raw), zlib.crc32(dir_packed) & 0xFFFFFFFF,
            data_offset, file_length, min(file_length, data_offset + 1024),
        )
        p_svg.write_bytes(hdr_wo_crc + struct.pack("<I", zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF) + dir_packed + (b"\x00" * pad) + bytes(payload))
    d_out = read_pbx(p_svg, load_counts=False)
    assert list(d_out["var"]["svg_category"][:3]) == ["none", "spatial", "periodic"]


def test_pbx_frozen_contract_held_back_blocks_and_fractional_counts(tmp_path):
    """Frozen PBX1 contract: all 7 legacy held-back blocks are stripped by name, and fractional float32 counts survive bit-identically."""
    from fissure._pbx import HELD_BACK_BLOCKS

    rng = np.random.default_rng(77)
    n_c, n_g = 24, 12
    frac = np.zeros((n_c, n_g), dtype=np.float32)
    frac[:12, :6] = np.array([0.25, 1.5, 2.75, 12.375, 0.125, 3.5], dtype=np.float32)
    frac[12:, 6:] = np.array([0.5, 4.25, 15.625, 0.75, 2.125, 8.875], dtype=np.float32)
    C_frac = sparse.csr_matrix(frac)

    base_p = write_synthetic_pbx(tmp_path / "base_hb.pbx", C_frac, latent=None)
    raw_ok = bytearray(base_p.read_bytes())
    with PbxReader(base_p) as r0:
        d_hb = dict(r0.directory)
        payload = bytearray(raw_ok[r0.data_offset :])
        extra_blocks = []
        for hb_name in sorted(HELD_BACK_BLOCKS):
            while len(payload) % 8:
                payload.append(0)
            off = len(payload)
            arr = rng.random(n_c, dtype=np.float32)
            raw_blk = _shuffle(arr)
            packed = _deflate_raw(raw_blk)
            payload.extend(packed)
            extra_blocks.append({
                "name": hb_name, "type": "column", "codec": CODEC_DEFLATE,
                "offset": off, "size": len(packed), "raw": len(raw_blk),
                "crc": zlib.crc32(packed) & 0xFFFFFFFF,
                "arrays": [{"name": hb_name.split("/", 1)[-1], "dtype": "f32", "shape": [n_c], "filter": "shuffle", "at": 0, "bytes": len(raw_blk)}],
            })
        d_hb["blocks"] = list(d_hb["blocks"]) + extra_blocks
        dir_raw = json.dumps(d_hb).encode("utf-8")
        dir_packed = _deflate_raw(dir_raw)
        pad = (8 - ((HEADER_LENGTH + len(dir_packed)) % 8)) % 8
        data_offset = HEADER_LENGTH + len(dir_packed) + pad
        file_length = data_offset + len(payload)
        hdr_wo_crc = struct.pack(
            "<8sHHIQIIIIIIQI", MAGIC, VERSION, HEADER_LENGTH, r0.flags, r0.n_cells, r0.n_genes,
            HEADER_LENGTH, len(dir_packed), len(dir_raw), zlib.crc32(dir_packed) & 0xFFFFFFFF,
            data_offset, file_length, min(file_length, data_offset + 1024),
        )
        hb_p = tmp_path / "held_back_7.pbx"
        hb_p.write_bytes(hdr_wo_crc + struct.pack("<I", zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF) + dir_packed + (b"\x00" * pad) + bytes(payload))

    out = read_pbx(hb_p)
    for hb_name in HELD_BACK_BLOCKS:
        col = hb_name.split("/", 1)[-1]
        assert col not in out["obs"], f"Held-back block {hb_name} leaked into obs!"
    assert "flow" not in out["uns"]["pbx"]
    # Fractional float32 values preserved bit-for-bit without floor/int cast!
    assert out["X"].dtype == np.float32
    assert np.array_equal(out["X"].toarray(), frac)


def test_pbx_r2_hostile_overflow_negative_wrap_and_meta_tools_rheon(tmp_path):
    """Regression tests for hostile shape overflow, uint32>=2**31 index wrap, unprefixed held-back blocks, and meta.tools.rheon."""
    from fissure._pbx import _decode_array

    # 1. Arbitrary-precision math.prod catches 64-bit integer wrap in shape=[1<<35, 1<<35] -> PbxError (never ValueError!)
    with pytest.raises(PbxError, match="byte size"):
        _decode_array(b"\x00" * 16, {"name": "wrap", "dtype": "f32", "shape": [1 << 35, 1 << 35], "at": 0, "bytes": 0})

    # 2. uint32 >= 2**31 (or >= n_genes) in shard index raises PbxError before int32 cast (zero negative wrap!)
    with pytest.raises(PbxError, match="out of bounds"):
        PbxReader._checked_int32_indices(np.array([0, 0x80000005], dtype=np.uint32), upper=100, kind="cell")
    with pytest.raises(PbxError, match="out of bounds"):
        PbxReader._checked_int32_indices(np.array([0, 100], dtype=np.uint32), upper=100, kind="cell")
    with pytest.raises(PbxError, match="Non-monotonic"):
        PbxReader._validate_shard_table({"start": [0, 5, 3, 10], "offset": [0, 0, 0], "size": [0, 0, 0], "raw": [0, 0, 0], "values": [0, 0, 0], "crc": [0, 0, 0]}, 10, "cell")

    # 3. Unprefixed held-back block names ("flow", "pseudotime") & meta["tools"]["rheon"] stripped cleanly!
    C, X_lat, _, _ = _make_clustered_data(seed=91, n_per=10)
    bp = write_synthetic_pbx(tmp_path / "base_r2.pbx", C, latent=X_lat)
    raw = bytearray(bp.read_bytes())
    with PbxReader(bp) as r0:
        d_mod = dict(r0.directory)
        d_mod["meta"] = dict(d_mod["meta"], tools={"fissure": "0.23.2", "rheon": "0.1.0"})
        payload = bytearray(raw[r0.data_offset :])
        for nm in ("flow", "pseudotime"):
            while len(payload) % 8: payload.append(0)
            off = len(payload)
            rb = _shuffle(np.zeros(r0.n_cells, dtype=np.float32))
            pk = _deflate_raw(rb)
            payload.extend(pk)
            d_mod["blocks"] = list(d_mod["blocks"]) + [{
                "name": nm, "type": "column", "codec": CODEC_DEFLATE,
                "offset": off, "size": len(pk), "raw": len(rb),
                "crc": zlib.crc32(pk) & 0xFFFFFFFF,
                "arrays": [{"name": nm, "dtype": "f32", "shape": [r0.n_cells], "filter": "shuffle", "at": 0, "bytes": len(rb)}],
            }]
        dr = json.dumps(d_mod).encode("utf-8"); dp = _deflate_raw(dr)
        pad = (8 - ((HEADER_LENGTH + len(dp)) % 8)) % 8
        doff = HEADER_LENGTH + len(dp) + pad; flen = doff + len(payload)
        hw = struct.pack("<8sHHIQIIIIIIQI", MAGIC, VERSION, HEADER_LENGTH, r0.flags, r0.n_cells, r0.n_genes,
                         HEADER_LENGTH, len(dp), len(dr), zlib.crc32(dp) & 0xFFFFFFFF, doff, flen, min(flen, doff + 1024))
        p_mod = tmp_path / "unpref_hb.pbx"
        p_mod.write_bytes(hw + struct.pack("<I", zlib.crc32(hw) & 0xFFFFFFFF) + dp + (b"\x00" * pad) + bytes(payload))
    with PbxReader(p_mod) as r1:
        assert "flow" not in r1.blocks and "pseudotime" not in r1.blocks
        assert "rheon" not in r1.meta.get("tools", {})
        assert r1.meta["tools"]["fissure"] == "0.23.2"


def test_pbx_r2_panbiota_delegation_mock_and_uns_panbiota(tmp_path, monkeypatch):
    """Verify optional panbiota_pbx delegation calls open_pbx()/PbxFile.open() (never PbxFile(str)) and preserves uns['pbx'] + X_latent."""
    import types

    C, X_lat, _, ctypes = _make_clustered_data(seed=93, n_per=15)
    p = write_synthetic_pbx(tmp_path / "del.pbx", C, latent=X_lat, cell_types=ctypes)

    called = {"open_pbx": 0, "closed": 0}
    class _FakeAd:
        def __init__(self, X, obsm):
            self.X = X
            self.obsm = obsm
            self.uns = {"panbiota": {"accession": "MOCK_1"}}
    class _FakePbxFile:
        def __init__(self, src):
            raise TypeError("PbxFile.__init__ expects a Source, not str!")
        def to_anndata(self):
            return _FakeAd(C, {"X_latent": X_lat})
        def close(self):
            called["closed"] += 1
    def _fake_open_pbx(path):
        called["open_pbx"] += 1
        obj = object.__new__(_FakePbxFile)
        return obj

    fake_mod = types.ModuleType("panbiota_pbx")
    fake_mod.open_pbx = _fake_open_pbx
    fake_mod.PbxFile = _FakePbxFile
    monkeypatch.setitem(sys.modules, "panbiota_pbx", fake_mod)

    ad = read_pbx(p, as_anndata=True, load_counts=True)
    assert called["open_pbx"] == 1 and called["closed"] == 1
    assert ad.uns["pbx"]["accession"] == "MOCK_1"
    assert fissure.tl._representation(ad, None) == {"use_rep": "X_latent"}


def test_pbx_r2_hostile_width4_uint32_wrap_file_and_dict_cat_bounds(tmp_path):
    """End-to-end hostile valid-CRC .pbx with index_width=4, gaps[0]=0x80000005 must raise PbxError (never SIGSEGV!), plus dictionary & category bounds."""
    n_c, n_g = 4, 8
    sizes = np.array([1, 0, 0, 0], dtype="<u4")
    gaps = np.array([0x80000005], dtype="<u4")
    codes = np.array([0], dtype=np.uint8)
    raw_sh = _shuffle(sizes) + _shuffle(gaps) + codes.tobytes()
    pk_sh = _deflate_raw(raw_sh)
    gsizes = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype="<u4")
    raw_gsh = _shuffle(gsizes) + _shuffle(gaps) + codes.tobytes()
    pk_gsh = _deflate_raw(raw_gsh)
    pad_g = (8 - (len(pk_sh) % 8)) % 8
    g_off = len(pk_sh) + pad_g
    payload = pk_sh + (b"\x00" * pad_g) + pk_gsh
    lut = np.array([1.0], dtype="<f4")
    d = {
        "format": "pbx", "version": VERSION, "meta": {"accession": "HOSTILE"},
        "blocks": [],
        "counts": {
            "dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
            "escape": ESCAPE,
            "cells": {"codec": CODEC_DEFLATE, "index_width": 4, "start": [0, n_c],
                      "offset": [0], "size": [len(pk_sh)], "raw": [len(raw_sh)], "values": [1],
                      "crc": [zlib.crc32(pk_sh) & 0xFFFFFFFF]},
            "genes": {"codec": CODEC_DEFLATE, "index_width": 4, "start": [0, n_g],
                      "offset": [g_off], "size": [len(pk_gsh)], "raw": [len(raw_gsh)], "values": [1],
                      "crc": [zlib.crc32(pk_gsh) & 0xFFFFFFFF]},
        },
    }
    dr = json.dumps(d).encode("utf-8"); dp = _deflate_raw(dr)
    pad = (8 - ((HEADER_LENGTH + len(dp)) % 8)) % 8
    doff = HEADER_LENGTH + len(dp) + pad; flen = doff + len(payload)
    hw = struct.pack("<8sHHIQIIIIIIQI", MAGIC, VERSION, HEADER_LENGTH, 0, n_c, n_g,
                     HEADER_LENGTH, len(dp), len(dr), zlib.crc32(dp) & 0xFFFFFFFF, doff, flen, flen)
    p_bad = tmp_path / "hostile_u32_wrap.pbx"
    p_bad.write_bytes(hw + struct.pack("<I", zlib.crc32(hw) & 0xFFFFFFFF) + dp + (b"\x00" * pad) + payload)

    with pytest.raises(PbxError, match="out of bounds"):
        Fissure("cpu").fit(p_bad)
    with PbxReader(p_bad) as r:
        with pytest.raises(PbxError, match="out of bounds"):
            r.read_counts_csr(force_gene_fallback=True)

    # Oversized dictionary (> 256 f32 entries) raises PbxError!
    d2 = json.loads(json.dumps(d))
    d2["counts"]["dictionary"] = base64.b64encode(np.zeros(300, dtype="<f4").tobytes()).decode("ascii")
    dr2 = json.dumps(d2).encode("utf-8"); dp2 = _deflate_raw(dr2)
    pad2 = (8 - ((HEADER_LENGTH + len(dp2)) % 8)) % 8
    doff2 = HEADER_LENGTH + len(dp2) + pad2; flen2 = doff2 + len(pk_sh)
    hw2 = struct.pack("<8sHHIQIIIIIIQI", MAGIC, VERSION, HEADER_LENGTH, 0, n_c, n_g,
                      HEADER_LENGTH, len(dp2), len(dr2), zlib.crc32(dp2) & 0xFFFFFFFF, doff2, flen2, flen2)
    p_dict = tmp_path / "bad_dict.pbx"
    p_dict.write_bytes(hw2 + struct.pack("<I", zlib.crc32(hw2) & 0xFFFFFFFF) + dp2 + (b"\x00" * pad2) + pk_sh)
    with pytest.raises(PbxError, match="dictionary"):
        PbxReader(p_dict)

    # OOB category code raises PbxError!
    with pytest.raises(PbxError, match="out of bounds"):
        PbxReader._checked_categories(np.array([0, 5], dtype=np.uint8), ["A", "B"], "cell/cell_type")
