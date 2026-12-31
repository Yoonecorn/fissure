# FISSURE

> Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source suite of zero-tuning computational biology methods (`pip install panbiota`).

**Zero-tuning, GPU-accelerated hierarchical clustering with calibrated null rejection.**

[![PyPI](https://img.shields.io/pypi/v/fissure-cluster.svg)](https://pypi.org/project/fissure-cluster/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/openevidence/fissure/blob/main/LICENSE)

FISSURE (`fissure-cluster`) replaces resolution-parameter clustering tools such as Leiden and Louvain. It returns a single cluster when data has no real group structure, finds rare cell types down to 0.05% of a dataset, and runs natively on CPU and NVIDIA GPUs with only `numpy` and `scipy` required.

![FISSURE benchmark overview](https://raw.githubusercontent.com/openevidence/fissure/main/docs/fig1_benchmark_overview.png)

*Figure 1: Null calibration, rare-cell recovery, hierarchy recovery, and clustering accuracy across nine real datasets compared with Leiden, Louvain, PhenoGraph, and HDBSCAN. Full release history is in [CHANGELOG.md](https://github.com/openevidence/fissure/blob/main/CHANGELOG.md).*

## Why use FISSURE

- **No tuning knobs:** You never need to sweep a resolution parameter, a neighborhood size, or a cluster count.
- **Calibrated null rejection:** Homogeneous clouds, smooth trajectories, heavy-tailed noise, and count tables of one cell type with a continuous range of depths almost always return one cluster instead of splitting into false groups.
- **Rare groups and hierarchy in one fit:** FISSURE separates rare subpopulations alongside large clusters without breaking up the big group, and `cut(k)` reads out coarser levels from the same hierarchy.
- **Scales to 150M points on one GPU:** On one L4 GPU, FISSURE clusters a simulated table of 10M points in 45 seconds and one of 150M points in under 15 minutes. The larger fit takes under 7 GiB of host memory, 11.5 GiB of GPU memory and about 18 GiB of temporary disk space. Backed raw-count `.h5ad` files are streamed from disk.
- **Online assignment and novelty detection:** `predict()` and `predict_proba()` map unseen points onto fitted clusters and flag genuinely novel cell types that were not present during fitting.

![FISSURE scaling, memory, and online transfer](https://raw.githubusercontent.com/openevidence/fissure/main/docs/fig2_scaling_and_stability.png)

*Figure 2: Runtime and peak host memory up to 150M points on one L4 GPU (left and top right), held-out transfer accuracy on unseen cells (bottom left), and novel-class detection accuracy on held-out cell types (bottom right).*

## Installation

```bash
pip install fissure-cluster
```

Prebuilt native wheels ship for Linux and macOS 12 or later (x86_64 and arm64) and require only `numpy` and `scipy`. GPU acceleration activates automatically when CUDA is available. Elsewhere pip compiles the kernels, which needs a C++20 compiler. Without one, install the slower pure-Python version with `pip install 'fissure-cluster[fallback]'`, which adds `numba`.

## Quick start

```python
import numpy as np
from fissure import Fissure

X = np.random.default_rng(0).standard_normal((5000, 50)).astype(np.float32)
model = Fissure().fit(X)
print(model.n_clusters_)  # 1 on a homogeneous cloud

# Assign unseen points, score novelty, and save without pickle
probs, novelty = model.predict_proba(X[:100])
labels = probs.argmax(axis=1)
model.save("model.npz")
reloaded = Fissure.load("model.npz")
```

### Scanpy, AnnData, and precomputed graphs

```python
import fissure.tl as ftl

ftl.fissure(adata)                                    # auto-picks X_scVI, X_pca_harmony, X_meniscus, or X_pca
ftl.fissure(adata, obsp="connectivities")             # cluster a BBKNN or WNN affinity graph
ftl.fissure(adata, restrict_to=("fissure", ["0"]))    # subcluster one group in place
ftl.cut(adata, n_clusters=8)                          # slice a coarser cut without refitting
ftl.predict(query_adata, adata)                       # assign unseen cells and novelty scores
```

### Panbiota `.pbx` files and CLI

FISSURE reads local Panbiota `.pbx` files, remote HTTP Range URLs, and backed `.h5ad` files directly with zero extra dependencies. When an input has no precomputed embedding and more than fifty features, FISSURE automatically streams normalization, variable-feature selection, and PCA before clustering, and it aligns cross-file `.pbx` queries by gene identifier.

```python
from fissure import Fissure, read_pbx

model = Fissure().fit("sample.pbx")
labels = model.predict("query.pbx")
table = read_pbx("sample.pbx")
```

```bash
fissure atlas.h5ad --threads 16 -o clustered.h5ad
fissure sample.pbx -o labels.tsv
fissure query.pbx --predict-ref sample.pbx -o predictions.tsv.gz
fissure embedding.npz --rep X_pca --device gpu -o labels.csv
```

## How it works

FISSURE builds an adaptive, reversible contact graph scaled to each point's local neighborhood and proposes candidate groups by spectral sweep. It then greedily merges any pair of groups whose diffusion separation fails an analytical likelihood and unimodal spread check against the surrounding points, repeating a held-out second look when high-dimensional noise obscures low-dimensional structure. Above 65,536 points it first works on representative sites, then fits every group that lost detail again on all of its own points. The complete mathematical derivation and the remaining internal analytical constants are documented in [METHOD.md](https://github.com/openevidence/fissure/blob/main/METHOD.md).

## Limitations

- **Densely overlapping rare subtypes:** Spiked rare populations down to 0.2% are recovered cleanly, while tightly overlapping rare lineages inside large atlases such as mouse retina and fly brain still have headroom (Figure 1, Panel D).
- **Large memory-mapped tables:** When clustering 100M or more rows on one GPU, temporary files of about two thirds of the table's size are written inside `TMPDIR` and removed on exit.
- **Speed on small tables:** On a CPU and up to 70,000 points, Louvain is 1.3 to 3.3 times as fast as FISSURE on the nine datasets of Figure 1, and default Leiden 0.5 to 1.3 times.
- **Resolution chosen with the labels:** With the best of five resolutions for each dataset, which only known labels can tell, Leiden is slightly more accurate on average and clearly better on rare types (Figure 1, Panel F).
- **Large atlases:** FISSURE often reports more clusters than the annotation has types, so ARI against broad labels is low. Use `cut(k)` for a coarser view.
- **Few cells in many dimensions:** With 300 cells or fewer in 50 dimensions, groups that lie 4 standard deviations apart are sometimes merged; at 5 they are found.
- **Two sequencing depths:** Cells of one type that were sequenced at two depths, a factor of 3 or more apart, form two clouds after the usual normalization and logarithm, and FISSURE reports both. Use a representation that corrects for the batch, or fit each batch on its own.
- **A few distinct rows, each repeated exactly:** Such a table has no spread to judge distances by, and FISSURE returns one cluster with a warning. It has to: the categories of a one-hot column are the same table at another scale. If each distinct row is a group, `numpy.unique(X, axis=0, return_inverse=True)` gives the answer.
- **Neighbor graphs of a single cloud:** `fit_graph` and `obsp=` can split one low-dimensional cloud into several groups, because its neighbor graph has smooth modes of its own. When you have coordinates, cluster those.
- **Very small groups in very large ones:** A group is looked at with at most 65,536 sites, so a few dozen points inside one group of several hundred thousand can stay hidden.
- **Groups of about 20 cells in coordinates of few dimensions:** In coordinates of 7 or 8 dimensions, such as those of Meniscus, groups of about 50 cells are mostly found and groups of about 20 often missed. In 50 principal components, compact groups of 20 cells are mostly found.
- **Genes that are on or off:** In count data where one highly expressed gene is off in part of a cell type by chance, the principal components can show two separate clouds, and FISSURE can report both. This gets more common with more cells per type. For the same reason, a table whose genes were each shuffled on their own is not free of groups when a few such genes dominate it: without scaling the genes, 2 of 15 shuffles of a mouse cortex dataset are split, and 10 of 15 larger tables drawn from its shuffled genes (Figure 1, Panel B). With scaling, none of the 15 shuffles is. Pearson residuals make such clouds from genes seen in a few dozen cells: of 120 tables of one cell type, 50 are split. After leaving out genes seen in fewer than 50 of 10,000 cells, none of 60 is.
- **Many close groups in high dimensions:** When a dozen groups lie about 4.5 standard deviations from one large group in 50 dimensions, FISSURE often reports too few of them or a single cluster. Dozens of clusters at identical distances from each other can also be under-split.
- **Internal analytical constants:** FISSURE exposes zero user-facing clustering parameters, though a few internal dimensionless constants remain and are listed in [METHOD.md](https://github.com/openevidence/fissure/blob/main/METHOD.md).

## Reproduce

With nothing installed but FISSURE, [`benchmarks/reproduce_public.py`](https://github.com/openevidence/fissure/blob/main/benchmarks/reproduce_public.py) checks nulls, rare groups, transfer and the command line in a few seconds, and `python3 benchmarks/reproduce.py --quick` checks nulls and invariances. `python3 benchmarks/reproduce.py --all --data-dir ./data` runs the public benchmarks and needs `scikit-learn`. [`benchmarks/false_splits.py`](https://github.com/openevidence/fissure/blob/main/benchmarks/false_splits.py) makes the tables without groups behind Figure 1, Panel B.

## Citation and license

If you use FISSURE in published work, please cite [CITATION.cff](https://github.com/openevidence/fissure/blob/main/CITATION.cff):

```bibtex
@software{tarashansky2026fissure,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {FISSURE: Zero-tuning, GPU-accelerated hierarchical clustering with calibrated null rejection},
  year    = {2026},
  version = {0.29.0},
  url     = {https://github.com/openevidence/fissure},
  note    = {Corresponding author: OpenEvidence}
}
```

- **Release history:** [CHANGELOG.md](https://github.com/openevidence/fissure/blob/main/CHANGELOG.md)
- **Mathematical derivation:** [METHOD.md](https://github.com/openevidence/fissure/blob/main/METHOD.md)
- **License:** [MIT License](https://github.com/openevidence/fissure/blob/main/LICENSE)
