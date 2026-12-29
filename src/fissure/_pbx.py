"""Zero-dependency reference reader for PBX v1 (.pbx) cell files.

Implements the exact PBX1 v1 binary specification using only Python's standard
library (`zlib`, `struct`, `json`, `base64`, `urllib.request`) plus `numpy`
(with optional `scipy.sparse`, `anndata`/`pandas`, and `zstandard`/`compression.zstd`
or `panbiota_atlas` when available).

Key guarantees:
- Works identically on local paths (`str | os.PathLike`) and HTTP(S) Range URLs.
- Verifies header, directory, and block CRC-32 checksums on every read.
- Streams cell chunks natively via Zstandard (`compression.zstd` on Python 3.14+
  or `zstandard`) when installed, and transparently falls back to deflate-raw
  gene shards (pure stdlib `zlib`, zero extra dependencies) for bit-identical counts.
- Safe to vendor directly into any package as `_pbx.py` (no new mandatory deps,
  zero external portal coupling).
"""
from __future__ import annotations

import base64
import json
import math
import os
import struct
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Iterator

import numpy as np

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
_HELD_BACK_COLS = frozenset({
    "pseudotime", "flow", "branch", "fates",
    "fate_entropy", "cyclic_phase", "growth_rate",
})
HELD_BACK_BLOCKS = frozenset({*(f"cell/{c}" for c in _HELD_BACK_COLS), *_HELD_BACK_COLS})


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when `obj` is a `.pbx` file path, `.pbx` HTTP(S) URL, or has PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if codec == CODEC_NONE:
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        out = zlib.decompress(data, -15, raw_size or 1)
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
            out = _py_zstd.decompress(data)
        except Exception:
            pass
        if out is None:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts()` "
                    "which falls back automatically to deflate-raw gene shards."
                ) from exc
            out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    at, size = int(spec["at"]), int(spec["bytes"])
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"{spec.get('name', '?')}: array slice [{at}:{at + size}] out of bounds for block size {len(raw)}")
    if spec["dtype"] == "utf8":
        n = int(spec["shape"][0])
        if n < 0:
            raise PbxError(f"{spec.get('name', '?')}: negative utf8 length {n}")
        out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    if spec["dtype"] not in DTYPES:
        raise PbxError(f"{spec.get('name', '?')}: unsupported dtype {spec['dtype']!r}")
    dt = np.dtype(DTYPES[spec["dtype"]])
    shape = [int(x) for x in spec["shape"]]
    if any(x < 0 for x in shape):
        raise PbxError(f"{spec.get('name', '?')}: negative shape dimension in {shape}")
    expected_bytes = math.prod(shape) * dt.itemsize if shape else dt.itemsize
    if expected_bytes != size:
        raise PbxError(f"{spec.get('name', '?')}: byte size {size} != expected {expected_bytes} for shape {shape}")
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4):
        raise PbxError(f"Invalid shard geometry rows={rows}, nnz={nnz}, width={width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if q + nnz > b.size:
        raise PbxError(f"Truncated PBX shard: need >= {q + nnz} bytes, got {b.size}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(np.sum(sizes, dtype=np.uint64)) != nnz:
        raise PbxError(f"PBX shard row-size sum {int(np.sum(sizes, dtype=np.uint64))} != declared nnz {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    n_esc = int(np.count_nonzero(codes == ESCAPE))
    rem = b.size - (q + nnz)
    if rem != 4 * n_esc:
        raise PbxError(f"PBX shard escape payload {rem} bytes != 4 * {n_esc} escapes")
    if n_esc:
        values[codes == ESCAPE] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index, values


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")

    def read(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def close(self) -> None:
        pass


class PbxReader:
    """Lightweight reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._source = _HttpRangeSource(s) if s.lower().startswith(("http://", "https://")) else _FileSource(s)
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            self.meta: dict[str, Any] = dict(self.directory.get("meta", {}))
            self.meta.pop("flow", None)
            if isinstance(self.meta.get("tools"), dict):
                tools_copy = dict(self.meta["tools"])
                tools_copy.pop("rheon", None)
                self.meta["tools"] = tools_copy
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if b["name"].removeprefix("cell/") not in _HELD_BACK_COLS and not str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES)
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                raw_dict = base64.b64decode(c["dictionary"])
                if len(raw_dict) % 4 != 0 or len(raw_dict) > 256 * 4:
                    raise PbxError(f"Invalid PBX count dictionary length {len(raw_dict)} bytes")
                d = np.frombuffer(raw_dict, "<f4")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or (self.file_length > 0 and offset + size > self.file_length):
            raise PbxError(
                f"PBX read [{offset}:{offset + size}] out of bounds for file_length={self.file_length}"
            )
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
        return self.gene_names()

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def xy(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/xy").values())) if "cell/xy" in self.blocks else None

    def spatial(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/spatial").values())) if "cell/spatial" in self.blocks else None

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    @staticmethod
    def _checked_categories(arr: np.ndarray, cats: list[Any], name: str) -> np.ndarray:
        if not cats:
            if arr.size:
                raise PbxError(f"PBX categorical {name!r} has empty categories for {arr.size} codes")
            return np.asarray(cats, dtype=object)
        if arr.size:
            mn, mx = int(arr.min()), int(arr.max())
            if mn < 0 or mx >= len(cats):
                raise PbxError(f"PBX categorical {name!r} code range [{mn}, {mx}] out of bounds for {len(cats)} categories")
        return np.asarray(cats, dtype=object)

    def cell_column(self, name: str) -> Any:
        b = self.blocks[f"cell/{name}"]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            cats = self._checked_categories(arr, b["categories"], b["name"])
            return cats[arr]
        return arr

    @staticmethod
    def _validate_shard_table(t: dict[str, Any], expected_rows: int, kind: str) -> list[int]:
        starts = [int(x) for x in t["start"]]
        if len(starts) < (2 if expected_rows > 0 else 1) or starts[0] != 0 or starts[-1] != expected_rows:
            raise PbxError(f"Invalid PBX {kind} starts: expected 0..{expected_rows}, got {starts[:2]}..{starts[-1:]}")
        for i in range(len(starts) - 1):
            if starts[i + 1] < starts[i]:
                raise PbxError(f"Non-monotonic PBX {kind} starts at {i}: {starts[i]} > {starts[i + 1]}")
        n_sh = len(starts) - 1
        for k in ("offset", "size", "raw", "values", "crc"):
            if len(t[k]) != n_sh:
                raise PbxError(f"PBX {kind} table {k!r} length {len(t[k])} != {n_sh}")
        return starts

    @staticmethod
    def _checked_int32_indices(idx: np.ndarray, upper: int, kind: str) -> np.ndarray:
        if idx.size:
            mx = int(idx.max())
            if mx >= upper or mx >= (1 << 31):
                raise PbxError(f"PBX {kind} index {mx} out of bounds for axis length {upper}")
        return idx.astype(np.int32, copy=False)

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield `(row_start, row_end, indptr, indices, data)` CSR chunks over cells."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts = self._validate_shard_table(t, self.n_cells, "cell")
        width = int(t["index_width"])
        codec = int(t["codec"])
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut)
            idx32 = self._checked_int32_indices(idx, self.n_genes, "cell")
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx32, vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False):
        """Return full `(n_cells, n_genes)` float32 `scipy.sparse.csr_matrix`."""
        from scipy import sparse

        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            self._validate_shard_table(t_cells, self.n_cells, "cell")
            c_vals = [int(v) for v in t_cells["values"]]
            if any(v < 0 for v in c_vals):
                raise PbxError("Negative nnz count in PBX cell chunk table")
            total_nnz = sum(c_vals)
            indptr = np.empty(self.n_cells + 1, dtype=np.int64)
            indptr[0] = 0
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                if pos + nnz > total_nnz:
                    raise PbxError(f"PBX cell chunk nnz overflow: {pos + nnz} > {total_nnz}")
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            if pos != total_nnz:
                raise PbxError(f"PBX cell chunk total nnz {pos} != declared {total_nnz}")
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        # Pure-stdlib fallback via deflate-raw gene shards (zero external dependencies)
        t_genes = c.get("genes")
        if not isinstance(t_genes, dict):
            raise PbxError("PBX counts directory is missing 'genes' shard table")
        starts = self._validate_shard_table(t_genes, self.n_genes, "gene")
        width = int(t_genes["index_width"])
        codec = int(t_genes["codec"])
        val_counts = [int(v) for v in t_genes["values"]]
        if any(v < 0 for v in val_counts):
            raise PbxError("Negative nnz count in PBX gene shard table")
        total_nnz = sum(val_counts)
        g_indptr = np.empty(self.n_genes + 1, dtype=np.int64)
        g_indptr[0] = 0
        g_indices = np.empty(total_nnz, dtype=np.int32)
        g_data = np.empty(total_nnz, dtype=np.float32)
        pos = 0
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, val_counts[i], width, self._lut)
            idx32 = self._checked_int32_indices(idx, self.n_cells, "gene")
            nnz = vals.size
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            g_indices[pos : pos + nnz] = idx32
            g_data[pos : pos + nnz] = vals
            pos += nnz
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    def to_dict(self, *, load_counts: bool = True) -> dict[str, Any]:
        """Return a plain dict `{X, obs, var, obsm, uns}` usable without `anndata` or `pandas`."""
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = self._checked_categories(arr, b["categories"], b["name"])[arr]
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        var: dict[str, Any] = {"gene_name": self.gene_names(), "gene_id": self.gene_ids()}
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            var["svg_category"] = self._checked_categories(svg["category"], cats, "gene/svg")[svg["category"]] if cats else svg["category"]
        return {
            "X": self.read_counts_csr() if load_counts else None,
            "barcodes": self.barcodes(),
            "obs": obs,
            "var": var,
            "obsm": obsm,
            "uns": {"pbx": dict(self.meta)},
            "shape": (self.n_cells, self.n_genes),
        }

    def to_anndata(self, *, load_counts: bool = True):
        """Materialize as an `anndata.AnnData` matching `panbiota_atlas.PbxFile.to_anndata()`."""
        import anndata as ad
        import pandas as pd

        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                self._checked_categories(arr, b["categories"], b["name"]); obs[col] = pd.Categorical.from_codes(arr, b["categories"])
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        X = self.read_counts_csr() if load_counts else None
        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(obs, index=pd.Index(self.barcodes(), name="barcode")),
            var=pd.DataFrame({"gene_name": self.gene_names()}, index=pd.Index(self.gene_ids(), name="gene_id")),
            obsm=obsm,
        )
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            a.var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            a.var["svg_category"] = (
                (self._checked_categories(svg["category"], cats, "gene/svg"), pd.Categorical.from_codes(svg["category"], cats))[1] if cats else pd.Categorical(svg["category"])
            )
        a.uns["pbx"] = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))}
        return a


def read_pbx(
    source: str | os.PathLike[str] | PbxReader,
    *,
    as_anndata: bool = False,
    load_counts: bool = True,
) -> Any:
    """Open a `.pbx` file, URL, or `PbxReader` and return an `AnnData` (if `as_anndata=True`) or plain dict."""
    if isinstance(source, PbxReader):
        return source.to_anndata(load_counts=load_counts) if as_anndata else source.to_dict(load_counts=load_counts)
    if as_anndata and load_counts:
        pb = _open_panbiota_pbx(source)
        if pb is not None:
            try:
                if hasattr(pb, "to_anndata"):
                    ad = pb.to_anndata()
                    if "pbx" not in ad.uns:
                        meta = ad.uns.get("panbiota")
                        ad.uns["pbx"] = {
                            k: v for k, v in (meta.items() if isinstance(meta, dict) else ())
                            if isinstance(v, (str, int, float))
                        }
                    return ad
            except PbxError:
                raise
            except Exception as exc:
                raise PbxError(str(exc)) from exc
            finally:
                if hasattr(pb, "close"):
                    pb.close()
    with PbxReader(source) as r:
        return r.to_anndata(load_counts=load_counts) if as_anndata else r.to_dict(load_counts=load_counts)


def _open_panbiota_pbx(source: str | os.PathLike[str]):
    """Open a local `.pbx` path via optional `panbiota_pbx` / `panbiota_atlas` when installed, else None."""
    if isinstance(source, PbxReader):
        return None
    s = os.fspath(source)
    if s.lower().startswith(("http://", "https://")):
        return None
    for mod_name in ("panbiota_pbx", "panbiota_atlas"):
        try:
            mod = __import__(mod_name, fromlist=["open_pbx", "PbxFile"])
        except ImportError:
            continue
        opener = getattr(mod, "open_pbx", None)
        if opener is None:
            pbx_cls = getattr(mod, "PbxFile", None)
            opener = getattr(pbx_cls, "open", None) if pbx_cls is not None else None
        if opener is not None:
            try:
                return opener(s)
            except Exception as exc:
                raise PbxError(str(exc)) from exc
    return None


def load_pbx_matrix(
    source: str | os.PathLike[str] | PbxReader,
    *,
    rep: str = "auto",
) -> Any:
    """Load the clustering matrix from a `.pbx` path, URL, or open `PbxReader`.

    - ``rep="auto"`` (default): returns the dense float32 ``latent`` embedding when
      present (`shape == (n_cells, d)` with `d > 0`), else the float32 CSR ``counts`` matrix.
    - ``rep="latent"``: requires and returns the dense float32 ``latent`` block.
    - ``rep="counts"``: returns the `(n_cells, n_genes)` float32 CSR ``counts`` matrix.
    """
    if rep not in ("auto", "latent", "counts"):
        raise ValueError(f"Unsupported .pbx representation {rep!r}; expected 'auto', 'latent', or 'counts'.")
    owns = not isinstance(source, PbxReader)
    reader = PbxReader(source) if owns else source
    try:
        if rep in ("auto", "latent"):
            lat = reader.latent()
            if lat is not None and lat.ndim == 2 and lat.shape[0] == reader.n_cells and lat.shape[1] > 0:
                return np.ascontiguousarray(lat, dtype=np.float32)
            if rep == "latent":
                raise PbxError(f"PBX source {reader.path!r} does not contain a 'latent' block.")
        return reader.read_counts_csr()
    finally:
        if owns:
            reader.close()
