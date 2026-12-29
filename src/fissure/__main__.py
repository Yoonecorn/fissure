"""Command-line interface for FISSURE (`fissure input.pbx -o labels.tsv`)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import Fissure, __version__
from ._pbx import PbxReader, is_pbx_source, load_pbx_matrix_with_ref


def _load_cli_input(
    source: str, *, rep: str = "auto", pbx_ref: Optional[dict[str, Any]] = None
) -> tuple[Any, Optional[list[str]], Optional[dict[str, Any]]]:
    """Load an observations-by-features matrix, optional cell barcodes, and optional `.pbx` spec."""
    if is_pbx_source(source):
        with PbxReader(source) as reader:
            X, spec = load_pbx_matrix_with_ref(reader, rep=rep, pbx_ref=pbx_ref)
            barcodes = reader.barcodes()
        return X, barcodes, spec

    low = source.lower()
    if low.endswith(".npy"):
        return np.load(source, allow_pickle=False), None, None
    if low.endswith(".npz"):
        d = np.load(source, allow_pickle=False)
        try:
            key = rep if (rep != "auto" and rep in d) else ("X" if "X" in d else ("X_pca" if "X_pca" in d else d.files[0]))
            return d[key], None, None
        finally:
            d.close()
    if low.endswith(".h5ad"):
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError(
                "Reading .h5ad files via the CLI requires `anndata` (`pip install 'fissure-cluster[anndata]'`)."
            ) from exc
        adata = ad.read_h5ad(source)
        barcodes = [str(b) for b in adata.obs_names]
        if rep == "auto":
            X = adata.obsm["X_pca"] if "X_pca" in adata.obsm else adata.X
        elif rep in ("X", "counts"):
            X = adata.X
        elif rep in adata.obsm:
            X = adata.obsm[rep]
        else:
            raise KeyError(f"Representation {rep!r} not found in {source}.")
        return X, barcodes, None
    raise ValueError(f"Unsupported input format for {source!r}; expected .pbx (path or URL), .npy, .npz, or .h5ad.")


def _write_output(
    out_path: Optional[str],
    labels: np.ndarray,
    barcodes: Optional[list[str]],
    *,
    confidence: Optional[np.ndarray] = None,
    novelty: Optional[np.ndarray] = None,
) -> None:
    if out_path is not None and out_path.lower().endswith(".npy"):
        np.save(out_path, np.asarray(labels, dtype=np.int32))
        return
    sep = "," if (out_path is not None and out_path.lower().endswith(".csv")) else "\t"
    id_col = "barcode" if barcodes is not None else "index"
    cols = [id_col, "cluster"]
    if confidence is not None:
        cols.append("confidence")
    if novelty is not None:
        cols.append("novelty")
    lines = [sep.join(cols)]
    n = len(labels)
    for i in range(n):
        row = [barcodes[i] if barcodes is not None else str(i), str(int(labels[i]))]
        if confidence is not None:
            row.append(f"{float(confidence[i]):.6g}")
        if novelty is not None:
            row.append(f"{float(novelty[i]):.6g}")
        lines.append(sep.join(row))
    text = "\n".join(lines) + "\n"
    if out_path is None or out_path == "-":
        sys.stdout.write(text)
    else:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fissure",
        description="FISSURE: zero-tuning multiscale statistical-flow hierarchical clustering.",
    )
    p.add_argument("input", help="Input dataset (.pbx file or HTTP(S) URL, .npy, .npz, or .h5ad).")
    p.add_argument("-o", "--output", default=None, help="Output file (.tsv, .csv, or .npy; default stdout TSV).")
    p.add_argument(
        "--rep",
        default="auto",
        help="Matrix representation ('auto', 'latent', 'counts', or .h5ad obsm key; default: auto).",
    )
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"), help="Compute device (default: auto).")
    p.add_argument("--n-clusters", type=int, default=None, help="Optional target cluster count cut K.")
    p.add_argument(
        "--predict-ref",
        default=None,
        help="Optional reference dataset (.pbx/.npy/.npz/.h5ad); fit on reference and transfer labels to input.",
    )
    p.add_argument("--version", action="version", version=f"fissure {__version__}")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.predict_ref is not None:
        X_ref, _, ref_spec = _load_cli_input(args.predict_ref, rep=args.rep)
        X, barcodes, _ = _load_cli_input(args.input, rep=args.rep, pbx_ref=ref_spec)
        model = Fissure(device=args.device).fit(X_ref)
        probs, novelty = model.predict_proba(X)
        if args.n_clusters is not None:
            labels = model.predict(X, n_clusters=args.n_clusters)
            conf = None
        else:
            labels = np.argmax(probs, axis=1).astype(np.int32)
            conf = np.max(probs, axis=1).astype(np.float32)
        _write_output(args.output, labels, barcodes, confidence=conf, novelty=novelty)
    else:
        X, barcodes, _ = _load_cli_input(args.input, rep=args.rep)
        model = Fissure(device=args.device).fit(X)
        labels = model.cut(args.n_clusters) if args.n_clusters is not None else model.labels_
        _write_output(args.output, labels, barcodes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
