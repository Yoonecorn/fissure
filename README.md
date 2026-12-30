# FISSURE

**Zero-tuning, GPU-accelerated hierarchical clustering with calibrated null rejection.**

[![PyPI](https://img.shields.io/pypi/v/fissure-cluster.svg)](https://pypi.org/project/fissure-cluster/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

FISSURE (`fissure-cluster`) replaces resolution-parameter clustering tools such as Leiden and Louvain. It returns a single cluster when data has no real group structure, finds rare cell types down to 0.05% of a dataset, and runs natively on CPU and NVIDIA GPUs with only `numpy` and `scipy` required.

![FISSURE benchmark overview](docs/fig1_benchmark_overview.png)

*Figure 1: Null calibration, rare-cell recovery, hierarchy recovery, and clustering accuracy across nine real datasets compared with Leiden, Louvain, PhenoGraph, and HDBSCAN. Full release history is in [CHANGELOG.md](CHANGELOG.md).*

## Why use FISSURE

- **No tuning knobs:** You never need to sweep a resolution parameter, a neighborhood size, or a cluster count.
- **Calibrated null rejection:** Homogeneous clouds, smooth trajectories, heavy-tailed noise, and depth-only count tables return one cluster instead of splitting into false groups.
- **Rare groups and hierarchy in one fit:** FISSURE separates rare subpopulations alongside large clusters without breaking up the big group, and `cut(k)` reads out coarser levels from the same hierarchy.
- **Scales to 150M points on one GPU:** Native C++ and CUDA kernels cluster 10M points in 49 seconds and 150M points in under 15 minutes using under 7 GiB of host memory, with a pure-Python fallback included.
- **Online assignment and novelty detection:** `predict()` and `predict_proba()` map unseen points onto fitted clusters and flag genuinely novel cell types that were not present during fitting.

![FISSURE scaling, memory, and online transfer](docs/fig2_scaling_and_stability.png)

*Figure 2: Runtime and peak host memory up to 150M points on one L4 GPU (left and top right), held-out transfer accuracy on unseen cells (bottom left), and novel-class detection accuracy on held-out cell types (bottom right). Real-dataset accuracy and the 1M, 10M, and three-group 40M GPU fits were measured on v0.24.0; the 150M run and earlier carry-over rows are documented in [CHANGELOG.md](CHANGELOG.md).*

## Installation

```bash
pip install fissure-cluster
```

Prebuilt native wheels ship for Linux and macOS (x86_64 and arm64) and require only `numpy` and `scipy`. GPU acceleration activates automatically when CUDA is available.

## Quick start

```python
import numpy as np
from fissure import Fissure

X = np.random.default_rng(0).standard_normal((5000, 50)).astype(np.float32)
model = Fissure().fit(X)
print(model.n_clusters_)  # 1 on a homogeneous cloud

# Assign unseen points and score out-of-distribution novelty
probs, novelty = model.predict_proba(X[:100])
labels = probs.argmax(axis=1)
```

### Scanpy and AnnData

```python
import fissure.tl as ftl

ftl.fissure(adata, use_rep="X_pca")  # writes cluster labels to adata.obs["fissure"]
ftl.predict(query_adata, adata)      # assigns unseen cells and writes novelty scores
```

### Panbiota `.pbx` files and CLI

FISSURE reads local Panbiota `.pbx` files and remote HTTP Range URLs directly with zero extra dependencies. When a `.pbx` file has no precomputed latent embedding and more than fifty features, FISSURE automatically normalizes counts, selects variable features, and runs PCA before clustering, and it aligns cross-file queries by gene name. Cross-file transfer between independent per-file latent spaces raises a clear `ValueError` unless the files share an explicit basis.

```python
from fissure import Fissure, read_pbx

model = Fissure().fit("sample.pbx")
labels = model.predict("query.pbx")
table = read_pbx("sample.pbx")
```

```bash
fissure sample.pbx -o labels.tsv
fissure query.pbx --predict-ref sample.pbx -o predictions.tsv
```

## How it works

FISSURE builds an adaptive, reversible contact graph scaled to each point's local neighborhood and proposes candidate groups by spectral sweep. It then greedily merges any pair of groups whose diffusion separation fails an analytical likelihood and unimodal spread check against the surrounding points, repeating a held-out second look when high-dimensional noise obscures low-dimensional structure. The complete mathematical derivation and the nine remaining internal analytical constants are documented in [METHOD.md](METHOD.md).

## Limitations

- **Densely overlapping rare subtypes:** Spiked rare populations down to 0.2% are recovered cleanly, while tightly overlapping rare lineages inside large atlases such as mouse retina and fly brain still have headroom (Figure 1, Panel D).
- **Large memory-mapped tables:** When clustering 100M or more rows on one GPU, temporary spill files are written inside `TMPDIR` and removed on exit.
- **Equidistant high-dimensional mixtures:** Synthetic mixtures where dozens of clusters sit at identical pairwise distances in high dimensions can under-split because pairs lack a shared low-dimensional contrast.
- **Internal analytical constants:** FISSURE exposes zero user-facing clustering parameters, though nine internal dimensionless constants remain in the analytical score and are tracked in [METHOD.md](METHOD.md).

## Documentation, citation, and license

- **Release history:** [CHANGELOG.md](CHANGELOG.md)
- **Mathematical derivation:** [METHOD.md](METHOD.md)
- **Citation:** See [CITATION.cff](CITATION.cff)
- **License:** [MIT License](LICENSE)

## Citation

```bibtex
@software{tarashansky2026fissure,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {FISSURE: Zero-Tuning Multiscale Statistical-Flow Clustering},
  year    = {2026},
  url     = {https://github.com/openevidence/fissure},
  note    = {Corresponding author: OpenEvidence}
}
```
