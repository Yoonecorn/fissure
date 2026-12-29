# FISSURE (v0.24.0)

**Zero-tuning, GPU-accelerated hierarchical clustering with calibrated null rejection.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/fissure-cluster.svg)](https://pypi.org/project/fissure-cluster/)

FISSURE (`fissure-cluster`) replaces resolution-parameter clustering such as Leiden and Louvain. It returns a single cluster on homogeneous clouds, smooth trajectories, and skewed count nulls, recovers rare populations down to 0.05% of a dataset, and runs natively in C++20/CUDA with zero PyTorch or Numba required.

![FISSURE benchmark overview](docs/fig1_benchmark_overview.png)

*Figure 1: FISSURE v0.23.0 across null calibration, rare-cell recovery, hierarchy and real-atlas accuracy, against other methods at default and swept settings. Panel B counts are from v0.16.0, the last release run on that full set.*

## Why FISSURE?

- **Zero tuning knobs:** No resolution parameter, neighborhood size `k`, or cluster count `K` to sweep.
- **Calibrated null rejection:** Returns `K = 1` across isotropic/anisotropic Gaussians, heavy-tailed distributions, smooth trajectories, 1M-cell clouds, 10k-cell Pearson-residual nulls (0/60), CD14 Poisson depth nulls across log1p, scaled, raw, and binary views (0/40), 24 depth-preserving FACS Poisson redraws (0/24), multi-column categorical products of both equal (0/24 spot; 0/252 expanded) and unequal (0/42) cardinalities, uneven-rate Bernoulli tables (0/18), gene-shuffled mouse cortex counts (0/15 scaled; 1/15 unscaled), and sparse k-of-n grids (0/36 spot; 0/138 expanded).
- **Resolution-limit-free & hierarchical:** Separates 0.05%–0.5% rare populations alongside massive clusters without fragmenting giant clouds, while exposing exact multi-scale cuts via `cut(k)`.
- **Native speed & 100M single-L4 scaling:** Runs natively on CPU and NVIDIA GPU, clustering 10M cells in 13.5–15.6 s on an H100 (v0.16.0), 100M × 50 cells in 123.0–261.3 s on one L4 (v0.16.0), and 150M × 50 mapped cells (40 classes, ARI = 1.000) in 711.9 s (6.19 GiB peak host RAM, 11.48 GiB GPU VRAM) inside a strict 8.0 GiB RAM cap on one L4 (v0.19.0).

## How it works

FISSURE builds an adaptive reversible contact graph at local empty-ball scale, proposes candidate groups by spectral sweep, and greedily merges any pair whose diffusion separation fails an analytical likelihood and unimodal-spread test against a localized background.

The full mathematical derivation is in [METHOD.md](METHOD.md).

### What's new in v0.24.0

- **Zero-constant 1D outward radial spoke-tail law in `U1d` (C++ & Pure-Python parity):** Restricts `U1d`'s directional hub–spoke bypass along $\hat{u}_{\mathrm{out}} = (\mu_{\mathrm{spoke}} - \mu_{\mathrm{hub}})/\|\cdot\|$ to genuine outward-decaying heavy-tail rays (positive outward 3rd central moment and strictly larger 1D radial variance on the spoke than on the hub, zero threshold constants). Eliminates biological differentiation cone-star collapse (`cone_star_14021_25` rises from `0.7396` with `1` collapse to **`0.9112` with `0` collapses**; `K = [13, 13, 13, 13, 13]`), lifts Open-17 composite `0.7929 -> 0.7932`, mean ARI `0.7677 -> 0.7685`, and mean `|log K|` `0.3349 -> 0.3320` (`Drosophila 57k` `K = 243 -> 231`, ARI `0.2470 -> 0.2613`), and speeds paired 4-vCPU Open-17 wall time `51.73 -> 45.81 s` (`+12.9%`, peak RSS `562 -> 555 MiB`), while keeping heavy-tail and 5-class nulls clean (`0/18` `skewed_50d`, `0/60` Pearson, `0/6` `LogNormal(1.5)`, `270/270` `power270`) and `68/68` bit-exact NVIDIA L4 `CUDA == CPU` parity (`40M × 50` hard-`8 GiB` in `152.4 s`, `3.081 GiB` host RSS).
- **Exact support-boundary tie reflection & permutation invariance (`csrc/graph.hpp`, `_scope.py`, `_graph.py`):** Probes one neighbor past the support width (`min(n - 1, columns + 1)`) so exact ties straddling the support boundary `(m - 1, m)` enter the exact tie-shell path identically under `X`, `-X`, and row permutations (`<= 1e-12` Native == Pure-Python parity; `0/74` real-atlas diffs).
- **Full `AnnData` `read_pbx` cross-file `latent` transfer guard (`_pbx.py`, `tl.py`):** `read_pbx(..., as_anndata=True)` stamps `adata.uns['pbx']['file_id']` and `shared_latent_id` on both `panbiota_atlas` and zero-dep paths so `fissure.tl.predict()` refuses unaligned cross-file per-file `latent` transfer across all 4 path/`AnnData` combinations (`5/5` live Panbiota pairs refused with `ValueError`, while same-file and matching `shared_basis_id` transfer succeed).
- **Honest tradeoffs:** `Drosophila 57k` rare-type F1 shifts `0.4267 -> 0.4209` (Open-17 5-set mean rare F1 `0.5991 -> 0.5979`, while `Drosophila` ARI rises `0.2470 -> 0.2613`), and `Human heart 60k` ARI shifts `0.2385 -> 0.2344` (`K = 58` and rare-type F1 `0.3018` bit-exact; 9-atlas mean ARI `0.5302 -> 0.5297`).

### What's new in v0.23.4

- **Panbiota `.pbx` (`PBX1 v1`) real-world transfer & high-dimensional auto-projection fixes (zero new mandatory dependencies, zero clustering math changes):**
  - Loudly refuses unaligned cross-file per-file `.pbx` `latent` transfer with `ValueError` unless the query matches `file_id` or shares an explicit `shared_basis_id` (`14 / 14` real Panbiota cross-file pairs verified, zero silent chance-level labels).
  - Automatically runs deterministic pure-`numpy`/`scipy` `normalize_total(1e4) -> log1p -> HVG(<=2000) -> PCA(<=50)` (or finite-mean `NaN`-imputation + `HVG -> PCA` for float/proteomics tables) on high-dimensional non-`latent` `.pbx` files (`n_features > 50`) with strict gene-name-aligned cross-file transfer (`ValueError` on zero overlap): `CXG_D9ECDF7B` `>60 min -> 6.9 s`, `CXG_24DBD26D` `1,219 s K=1 -> 3.8 s K=4`, `BRUKER_COSMX` `254 s -> 9.2 s (ARI=0.946)`, `10X_XENIUM` `30.0 s -> 5.9 s (ARI=0.949)`, `PXD020586` `88.3 s -> 3.0 s`, `PXD086832` `1.2 s -> 0.4 s (ARI=0.244)`.
  - Hardens `_pbx.py` against hostile within-row modular wraparound, duplicate column indices, negative shard offsets/sizes, and malformed header bounds while preserving valid `PBX1` cross-row modular wrap.

### What's new in v0.23.3

- **Zero-math-change register-resident `Lanes<8>` SIMD (`csrc/base.hpp`, `csrc/spectrum.hpp`):** Replaces 64-byte stack-spilling `vdouble8` accumulators in `gather_dot`, `dot`, and `spectrum` with native-width register-resident `Lanes<8>` and direct zero-spill register `sum()` reductions. On matched 4-core CPU AB/BA benchmarks (AMD EPYC 9B14, g++ 14.2.0; smaller ~2%–10% gains on Intel Xeon PyPI wheels) across all 26 Open-17 + README-9 atlases (`0 / 52` SHA-256 label diffs across both ISAs), Open-17 wall time drops **80.47 -> 60.87 s (`1.322×` / `+32.2%`)** on `x86-64-v3` (AVX2 — Retina `1.392×`, Fly 57k `1.363×`, PBMC 68k `1.272×`) and **62.24 -> 59.45 s (`1.047×`)** on `x86-64-v4` (AVX-512), README-9 improves **64.93 -> 61.13 s (`1.062×`)** on AVX2 and **60.23 -> 59.16 s (`1.018×`)** on AVX-512, and peak `VmHWM` drops `11.2–13.4 MiB` (`551.2 -> 537.8 MiB` AVX2).

### What's new in v0.23.1

- **Compiled C++20 `GroupedIndex` transfer voting (`1.56×–3.48×` faster `predict()` & `1.05×–3.04×` faster `predict_proba()` across all 7 real atlases with `0` label diffs):** Replaces the Python per-cluster query loop and `_subball_cover` branch-and-bound in `_native/_core.py` (`-230` lines) with one persistent per-partition C++20 `GroupedIndex` (`csrc/grouped.hpp`) using cluster-outer active-query compaction and exact per-subball triangle-inequality pruning (`margin = 0` [`1e-12` tie guard] for `predict()`, exact IEEE-754 float64 half-ULP for `predict_proba()`). Paired 4-core CPU AB/BA warm `predict()`/`predict_proba()` speedups: `Hydra 22k` **`3.48× / 1.49×`** (`0.521 -> 0.149 s`), `PBMC 3k` **`3.25× / 3.04×`** (`29.0 -> 8.9 ms`), `Human lung` **`3.20× / 1.23×`** (`0.910 -> 0.284 s`), `Heart 60k` (`K = 54`) **`2.77× / 1.48×`** (`2.897 -> 1.045 s`), `Immune 33k` **`2.42× / 1.27×`** (`0.953 -> 0.394 s`), `Fashion-MNIST 70k` **`1.76× / 1.05×`** (`1.283 -> 0.728 s`), and `MNIST 70k` **`1.56× / 1.10×`** (`1.629 -> 1.042 s`), with **`0 / 113,181` label diffs**, **`<= 8.7e-20` probability diff**, **`<= 2.22e-15` novelty diff**, **`0 / 26` Open-17 + README-9 `fit()` label diffs**, `1t == 4t == 8t` bit-exact determinism, and `0` new sensitive constants (`9` unchanged).
- **`numpy 2.6` compatibility:** Replaces the lone `np.append` call in `src/fissure/_parts.py:191` with `np.concatenate` (`0` `np.append` hits remaining across `src/` and `tests/`, passing `-W error::FutureWarning`).
- **Honest tradeoff:** On synthetic 50D isotropic disconnected Gaussian clouds (`tr.py` `K = 10/40`), `200k × 40` `predict()` runs `1.05×` faster (`20.12 -> 19.19 s`), while smaller `20k × 10` (`0.275 -> 0.300 s`) and `50k × 40` (`2.33 -> 2.62 s`) sit at `0.89–0.92×` because single-pass panel packing carries less spatial skip than `nearest.hpp`'s 16D PCA balls when isotropic spheres overlap tightly; see [CHANGELOG.md](CHANGELOG.md).

### What's new in v0.23.0

- **Two unified, zero-tuning geometric laws (zero new sensitive constants, zero regressions across all 26 real atlases and all 5 null classes):**
  - **Law 1 — Interval-Order-Statistic Projected Diffusion Clock (`fit()`):** Uses the exact empirical order-statistic interval on each site's pilot neighborhood (`csrc/clock.hpp`, `csrc/rows.hpp`, `csrc/cover.hpp`, mirrored in pure Python) together with `O(1)`-scratch streaming landmark clock assignment and double-precision survey leverage. Recovers `125×` heteroscedastic mixtures (`K = 3, ARI = 1.000`, `10/10` seeds), eliminates remote-cluster `grain()` collapses (`0/10`), lifts 270 distinct heteroscedastic width mixtures from `88/270` (`v0.21.0`) to **`270/270` (`100.0%`, `+182/-0`)** and 600 harder `2–128×` mixtures from `117/600` to **`368/600` (`+252/-1`)**, and lifts `50D` `4×`/`6×` tight-vs-diffuse `fit()` ARI to **`1.000`** with exact `CUDA == CPU == Python` parity and `0/26` label diffs on Open-17 (`17/17`) + README-9 (`9/9`).
  - **Law 2 — Stateless Within-Cluster Local-Shell Transfer & Exact Half-ULP Branch-and-Bound (`predict()` / `predict_proba()`):** Evaluates each cluster strictly on its own within-cluster local shells with zero-padding-invariant intrinsic subspace rank `rank_g` (`0.0` diff under `+200D` zero padding, stateless across `cut(k)` and disconnected components) and an exact IEEE-754 float64 half-ULP multi-subball triangle-inequality branch-and-bound (`0.0` novelty diff and `0` label flips vs brute-force all-`K`). Cures rare-cluster OOD inversion (`0.000 -> 1.000` across `15/15` seeds), heteroscedastic diffuse transfer (`0.779/0.795 -> 1.000`, `10/10` seeds, plus concentric `30D` `1.000`), and discrete/rotated-`float32` `tau2` inversion (`0.000 -> 1.000`, `p_wrong = 0.000000`), while boosting real-atlas online transfer (`MNIST 80/20` ARI `0.9254 -> 0.9347`, `MNIST` 4-split OOD AUROC `0.8985 -> 0.9399` [`+4.14 pp`], `Human lung` OOD AUROC `0.6743 -> 0.7527` [`+7.84 pp`], `Immune 33k` OOD `0.9160 -> 0.9265` [`+1.05 pp`], `Hydra` 80/20 ARI `0.6443 -> 0.6481`, and canonical 5-pair blood OOD `0.8488 -> 0.8500`).
- **Faster paired `fit()` on CPU & L4 GPU, unconfounded 40M RAM reduction, & `< 5 ms` reactive Merkle stack provenance (`fissure.tl.fissure`):** Paired AB/BA pure-`fit()` runs faster on both 8-core CPU (Open-17 `36.46 -> 34.70 s`, median `0.396 -> 0.292 s`; README-9 `33.21 -> 32.36 s`) and L4 GPU (Open-17 `61.48 -> 61.02 s`, median `0.723 -> 0.662 s`, `-22.5 MB` host RAM; `1M × 32` null `4.40 -> 4.18 s`, rare20 `29.27 -> 28.56 s`; unconfounded hard-`8.0 GiB` `40M × 50` `52.58 -> 50.85 s` and `2.95 -> 2.73 GiB` host RAM; same-L4 paired `10M × 32` rare20 `58.50 -> 59.25 s` at `1.29 GiB` true continuous peak VRAM). Adds zero-copy `< 5 ms` reactive SHA-256 input provenance in `fissure.tl.fissure()` (`csrc/provenance.hpp`, stamping `adata.uns[key_added]["provenance"]` and `adata.uns[key_added]["provenance_sha256"]`) across dense arrays and all 8 SciPy sparse/`sparray` formats.
- **Honest tradeoffs:** Stateless all-cluster local-shell evaluation trades higher `predict()`/`predict_proba()` wall time on large multi-cluster atlases (4-core Spot warm `predict()`: `MNIST 70k` `0.37 -> 1.68 s`, `Heart 60k` `K = 54` `0.25 -> 2.74 s`), slight transfer shifts on `PBMC 3k` 80/20 (`0.9082 -> 0.8840`), `Hydra` last-2 OOD (`0.9755 -> 0.9698`; 5-split mean rises `0.8343 -> 0.8368`), and `duo_zhengmix8eq` 80/20 5-pair OOD (`0.7850 -> 0.7803`; canonical 5-pair rises `0.8488 -> 0.8500`); see [CHANGELOG.md](CHANGELOG.md) for full receipts.

### What's new in v0.21.0

- **Zero-constant central-hub unimodality (`0/140` heavy-skew SKEW140, `0/18` skewed 50D):** A bulk core containing the global mean inside its RMS radius with at least two unimodal spokes only requires outward spokes to pass Grenander checks, cutting false splits from 7/140 to 0/140 on SKEW140 and 1/18 to 0/18 on skewed 50D.
- **New all-time rare-cell F1 (0.599) and higher showcase ARI (0.530):** Across the 17-cohort single-cell suite, mean rare-cell F1 rises to 0.5991 (Drosophila 57k 0.421 to 0.427; 0.2% FACS exact 0.876), while 9-atlas ARI rises 0.5297 to 0.5302 (Human heart 0.234 to 0.239; mean rare-cell F1 unchanged at 0.5463).
- **Enclosing-grain raw-piece pruning (faster than Leiden 1.0 on 9/9 showcase atlases):** Pruning second-look views when raw pieces collapse at the enclosing grain scale cuts median pure-fit latency 1.58× on L4 GPU (1.094 to 0.693 s) and 1.44× on 8-core CPU (0.500 to 0.347 s), and speeds up the 9-atlas CPU suite 1.15× (34.59 to 30.18 s).
- **Allocator opt-out & honest tradeoffs:** Set `FISSURE_NO_MALLOPT=1` to opt out of library-load glibc `mallopt(4 MiB)`. Finer Drosophila splitting (K = 230 to 243) shifts Open-17 mean composite 0.7932 to 0.7929 (-0.03 pp) and `|log K|` 0.332 to 0.335; see [CHANGELOG.md](CHANGELOG.md) for full paired timing receipts.

### What's new in v0.20.1

- **Bit-exact megascale speedup & -16% to -22% lower host RAM (`0` statistical math changes, `100%` SHA-256 label parity with v0.20.0):** Lazily defers `Group._settled()` until a sub-group passes `worth()` whenever raw piece count is strictly below affine rank, replaces scalar dot loops in `csrc/settle.hpp` with 256-row tiled AVX2/AVX-512 `RightFactor` GEMM, adds `shell=False` (`wants=1`) to `contacts()` for internal graph-only callers (`walk()`, `see()`, `open(own=True)`), and sets glibc `mallopt(M_MMAP_THRESHOLD, 4 MiB)` at library load (note: process-global glibc allocator threshold so temporary multi-megabyte workspaces return to the OS immediately). On strictly warm-cache, preloaded pure-`fit()` paired AB/BA benchmarks against v0.20.0: on one L4 GPU, 1M × 32 20-class 0.05% rare speeds up 1.50× (23.66 s to 15.77 s, -84.7 MB host RAM, VRAM flat at 1,330 MB), 1M × 32 Gaussian speeds up 1.15× (3.97 s to 3.46 s), 40M × 50 hard-8 GiB disk-mapped null speeds up 39.96 s to 38.50 s with lower host VmHWM (2.909 to 2.901 GiB; VRAM flat at 8.541 GiB), and 17-cohort Open-17 median per-cohort latency drops 5.1% (1.009 s to 0.958 s) with -10.2% lower host RAM (916.3 to 822.6 MB; VRAM flat at 364 MB); on 8-core CPU, 1M × 32 20-class rare speeds up 1.26× (80.08 s to 63.73 s, -16.7% host RAM: 0.894 to 0.745 GB), 1M × 32 Gaussian speeds up 1.07× (17.08 s to 15.91 s), Open-17 total pure-fit wall improves 43.68 s to 43.44 s with -22.4% lower host RAM (0.638 to 0.495 GB), README-9 total pure-fit wall improves 46.00 s to 45.56 s with -18.1% lower host RAM (0.725 to 0.593 GB), and wide 3,000 × 20,000 null improves 100.71 s to 100.37 s with -76 MB host RAM (2.012 to 1.936 GB). Honest minor tradeoffs from `mallopt(4 MiB)`: paired L4 Open-17 total pure-fit sum ticks +1.04% (76.85 s to 77.65 s), 8-core CPU Open-17 median per-cohort pure-fit ticks +2.14% (0.590 s to 0.602 s), and connected wide 3,000 × 20,000 (K = 20) CPU wall ticks +0.76% (91.67 s to 92.37 s at -75 MB lower host RAM: 2.011 to 1.936 GB). Verified bit-identical SHA-256 labels across all 17 Open-17 cohorts, all 9 showcase atlases, 1M null, 1M rare20, and wide tables, 6/6 Clang 18 & GCC 13 3-ISA `-Werror` clean, Clang 18 ASan+UBSan+`-ftrivial-auto-var-init=pattern` clean, and 156 Native + 85 Pure-Python core tests passing under `-W error::ResourceWarning`.

### What's new in v0.20.0

- **Completed held-out second look for noise-diluted low-dimensional clusters (zero tuning knobs):** When the full-dimensional first look leaves a connected table or settled sub-group unsplit, FISSURE evaluates a deterministic, Euclidean-isometry-invariant held-out split (`src/fissure/_view.py`, `csrc/ballot.hpp`, `csrc/strides.hpp`, `csrc/settle.hpp`) to test whether neighbor structure recurs across disjoint halves. When certified, FISSURE clusters on denoised view contacts while evaluating full-dimensional centroids, spreads, and innovation (`Passage.between`) and running an intact-block velocity-clock (`HY`) sweep before greedy merges.
- **New all-time record on rare-cell recovery and noisy overlapping mixtures:** Across the 17-cohort open single-cell suite, mean 5-dataset rare-type F1 jumps +2.40 percentage points from 0.5739 to 0.5979 (Mouse retina rare-type F1 jumps +7.96 pp from 0.2333 to 0.3129 with ARI rising 0.9009 to 0.9056 and Macro-F1 rising 0.3074 to 0.3676; Drosophila 57k rare-type F1 jumps +4.07 pp from 0.3802 to 0.4209 with ARI rising 0.2216 to 0.2613; 0.2% sorted blood stays exact at 0.8763), lifting Open-17 composite from 0.7905 to 0.7932, ARI from 0.7666 to 0.7685, NMI from 0.8063 to 0.8070, and Macro-F1 from 0.7988 to 0.8040. On simulated negative-binomial single-cell counts with 45+ noise dimensions, mean ARI rises +30.7 pp (0.357 to 0.664 at 2,000–5,000 cells) and +24.8 pp (0.654 to 0.902 at 20,000 cells), and on 50D round mixtures ARI rises +6.9 pp (0.299 to 0.367), while all 9 showcase atlases hold parity (mean ARI 0.5297, NMI 0.7200; MNIST rises 0.9176 to 0.9186 at K = 10, PBMC 3k stays exact at 0.9382).
- **Zero regressions across all 11 core null suites and 121 continuous curves, plus hard-8 GiB 150M-cell scaling:** Equal/unequal categorical products (0/24, 0/42), uneven Bernoulli (0/18), sparse k-of-n (0/42), CD14 depth nulls across all four views (0/40), FACS Poisson redraws (0/24), 50D 5k trajectories (0/10), 121 continuous curves (18/121 == 18/121), heavy-skewed starbursts (`Gamma(0.22)` 0/3, `LogNormal(1.5)` 0/3, 133/140 across an expanded 140-table heavy-skew sweep), and scaled gene-shuffled mouse cortex (0/15) all hold clean. Native C++20 `fissure_forest`, `fissure_settle`, and 512-column slabbed wide-table Gram streaming keep matched 8-core CPU Open-17 runtime at 32.4 s (33.5 s across all 9 showcase atlases, faster than Leiden CPU on 8 of 9 showcase atlases (4.73 s vs 4.48 s on human lung)) and wide `3,000 x 20,000` (K = 20) peak host RAM flat at 1.914 GB (47.7 s, faster than v0.19.2). Verified inside a strict 8.0 GiB cgroup on one L4 GPU for both 40M × 50 null (K = 1, 41.1 s, 2.78 GiB host VmHWM, 0.19 GiB GPU VRAM) and 150M × 50 40-class mapped rows (exact K = 40, ARI = 1.000, 876.1 s, 6.75 GiB host VmHWM, 0.19 GiB GPU VRAM), with exact 5/5 3-way `CUDA == CPU == Python` parity (1.0000), exact `AVX512F`-off parity, zero Clang 18 and GCC 13 ASan/UBSan errors, and `159 + 90` tests passing under `-W error::ResourceWarning`. Honest tradeoffs: unscaled gene-shuffled mouse cortex (dominated by a single bimodal gene variance) splits in 1 of 15 seeds (0 of 15 when scaled), Open-17 mean `|log K|` moves 0.299 to 0.332 alongside finer Drosophila/Retina subtype discovery, mouse airway epithelium (`gse103354_trachea`) shifts ARI from 0.806 to 0.713 (K = 8 to 11 while preserving exact rare-cell F1: Tuft 0.881, Neuroendocrine 0.843, Ionocyte 0.762), and runtime increases from the held-out second look (matched 8-core CPU 1.55–1.74×: 18.55 to 32.35 s on Open-17 and 21.56 to 33.50 s on the 9 showcase atlases; paired L4 GPU 2.47× on Open-17 [23.49 to 58.04 s] and 2.85–3.66× on 1M-cell tables [2.55 to 7.27 s Gaussian, 10.35 to 37.87 s 20-class rare]).

### What's new in v0.19.2

- **Exact knot-free Grenander unimodality test for heavy-skewed starburst nulls (zero tuning knobs):** When velocity-clock exits stall, FISSURE tests each remaining forest contact with the exact O(M) Grenander (1956) Least Concave Majorant chord binomial log-likelihood ratio on the right tail, restricted to the D-dimensional Euclidean ball centered between the two blocks and applied only when other blocks physically occupy that ball with at least min(|A|, |B|) rows. Across heavy-skewed 50D coordinate-maximum starbursts at 40,000 and 200,000 rows (`Gamma(0.3)`, `Gamma(0.5)`, `Weibull(0.7)`), false splits drop from 7 of 18 (50 false clusters) to 0 of 18, `40k x 32 Gamma(0.22)` drops from 2 of 3 to 0 of 3, and `40k x 50 LogNormal(1.5)` drops from 2 of 3 to 0 of 3, while planted shifted mixtures (`40k x 75 Weibull(0.65) + 8`, 3 of 3 at K = 75) and 0.05% rare spikes (`25` cells in `50,305`, K = 6, ARI 0.998) stay intact.
- **All six 17-cohort metrics move up with lower host memory and faster CPU wall:** Open-17 composite rises from 0.7904 to 0.7905, ARI from 0.7664 to 0.7666, NMI from 0.8062 to 0.8063, Macro-F1 from 0.7987 to 0.7988, 5-dataset rare-type F1 from 0.5736 to 0.5739 (Drosophila 57k rare F1 0.379 to 0.380, ARI 0.219 to 0.222), and `|log K|` improves from 0.3005 to 0.2990, while all 9 showcase atlases keep exact label parity with v0.19.1, paired Open-17 CPU time drops from 14.5 s to 13.3 s, and Open-17 L4 total wall drops from 17.98 s to 17.62 s and peak host RAM drops from 1,050 MB to 966 MB (-84 MB).
- **Bounded-memory streaming C++20 and pure-Python parity with zero size caps:** The unimodality pass streams through `RowPages` with page retirement, uses `O(K * d)` column-parallel wide-table accumulation (keeping connected clustered `3,000 x 20,000` peak RAM flat vs v0.19.1) and automatic `<= 160 MiB` external K-way merge sort at megascale, with exact thread invariance, exact `CUDA == CPU == Python` parity (`1.0000`), exact `AVX512F`-off parity, zero ASan/UBSan errors under GCC 13 and Clang 18, and hard-8 GiB `40M x 50` verification (K = 1, 35.3 s, 2.94 GiB peak host RAM).

### What's new in v0.19.1

- **Zero-constant velocity-clock exit balance:** Replaces isotropic exit travel in `leaking()` with the exact one-pass velocity-clock energy (`lambda_ij = (d' Q d) / (d' B d)`) reusing the grounded mouth voltage already solved by conjugate gradients on both CPU and GPU (zero new constants, zero extra linear solves). Evaluates `B` and `Q` via a direct low-D path (`d <= 128`), 64-column SIMD slabs (`d > 128`), and an exact dual Gram form (`n < d`), eliminating any `d x d` allocation on wide tables (`3,000 x 8,000`: 36.1 s, 1.19 GB; `3,000 x 20,000`: 60.9 s, 1.89 GB, 1.14x faster than v0.19.0 (0.88x wall time)).
- **Cures unequal-cardinality products, uneven Bernoulli, small-N/D 2-hot grids, and shuffled cortex:** Drops unequal-cardinality multi-column one-hot false splits from 42/42 to 0/42 while preserving 12/12 planted doubled-factor positive controls, cuts uneven-rate independent Bernoulli false splits from 4/18 to 0/18, cuts small-N/D 2-hot sparse `k-of-n` false splits 14x (14/30 to 1/30), and confirms 0/15 false splits on 15-seed gene-shuffled mouse cortex count-PCA (down from 6/15 last measured in v0.16.0).
- **Zero accuracy regressions & full ASan/UBSan cleanliness:** Holds bit-identical 9/9 real-atlas parity with v0.19.0 (mean ARI 0.530, NMI 0.720, rare-group F1 0.546), improves 17-cohort mean |log K| error from 0.304 to 0.300 (PBMC 68k K=16 to K=15; composite 0.790, ARI 0.766, rare-group F1 0.574), runs 40M x 50 disk-mapped rows in 40.3 s inside a hard 8 GiB limit (2.94 GiB peak host VmHWM), and fixes a pre-existing small-dimension null-pointer offset in `csrc/nearest.hpp` so end-to-end ASan + UBSan passes with zero errors across all execution paths. Honest tradeoffs: paired L4 17-cohort wall shifts modestly from 18.5 s to 19.3 s and peak host VmHWM from 857 MB to 1,009 MB from per-edge velocity-clock storage, and heavy-skewed 50D order-statistic starburst nulls (`40k/200k` Gamma 0.3 / Weibull 0.7) remain 7/18 (unchanged from v0.19.0).

### What's new in v0.19.0

- **Unified noise-free statistical core (-2,689 net lines; -2,501 net source lines):** Replaces the radial-concentration noise model, global spectral chart, and bypass heuristics with Poisson-certified passage widths, spectrum-free centre priors, self-consistent local walk reach, one-sweep leaking merges using only the exact Poisson crowd bound (retiring the 1.5 exit-resistance slack and four radial-noise/strip constants), and parallel disk-paged recursive settling.
- **Zero false splits across discrete, continuous, and depth-preserving nulls:** Cuts sparse k-of-n false splits from 8/36 to 0/36 (0/138 expanded CPU grid), equal-cardinality multi-column one-hot from 2/24 to 0/24 (0/252 on the 2k-row expanded grid; 1/252 on a 5k-row 4x8 seed also split in v0.18.0; unequal-cardinality products split along the coarser factor, 36/42 in v0.18.0 and 42/42 in v0.19.0 after retiring the 1.5 exit slack), 50D smooth trajectories at 5,000 rows from 2/10 to 0/10 (1,200 rows 0/10, 600 rows 1/10, 300 rows 3/10), CD14 Poisson depth redraws (log1p, scaled, raw, binary) to 0/40, and 24 depth-preserving Poisson redraws across 5 FACS cell types to 0/24.
- **Higher accuracy, faster runtime, and hard-8 GiB scaling:** On the 17-cohort open single-cell suite, mean composite rises from 0.783 to 0.790, mean ARI from 0.757 to 0.766, and mean rare-type F1 across the 5 rare-type datasets (<1% classes) reaches 0.574 (up from 0.427 in v0.16.1). On the 9 real atlases below, mean ARI rises from 0.523 to 0.530 (Human lung 0.472 to 0.552, Human heart 0.163 to 0.235 with 99%-subsample median 0.235, Human immune 0.427 to 0.438, exact K=10 on MNIST and Fashion-MNIST), total 17-cohort L4 runtime drops 1.57x (30.6 s to 19.4 s 3-run means; medians 29.8 s to 18.9 s, 1.58x) with lower 3-run mean peak host RSS (665 to 612 MB; medians 652 to 600 MB), 10,000 x 512 2-hot L4 time drops 10.2x (184.1 s to 18.0 s), 40M x 50 disk-mapped rows run in 41.9 s inside a hard 8 GiB memory limit (2.84 GiB host VmHWM, 196 MB GPU VRAM), and 150M x 50 40-class disk-mapped rows (30 GB mmap, exact K=40, ARI=1.000) run in 711.9 s (1.48x faster than v0.18.0's 1,054 s, 6.19 GiB host VmHWM, 11.48 GiB GPU VRAM). Honest tradeoffs: raw FACS-sorted Zheng PBMC/Jurkat cohorts split in 7 of 8 runs (reflecting independently confirmed biological subpopulations such as plasma, cDC1, T, NK, and memory B cells, while true depth-preserving Poisson redraws remain 0/24), 9-atlas mean NMI shifts 0.725 to 0.720 (Paul15 0.510 to 0.427) and mean rare-group F1 shifts 0.558 to 0.546 (Heart rises 0.276 to 0.302, Hydra shifts 0.728 to 0.607), and Drosophila 57k ARI shifts 0.263 to 0.219 alongside higher Drosophila rare-group F1 (0.372 to 0.379) and higher 17-set mean ARI (0.757 to 0.766).

### What's new in v0.18.0

- **Up to 2.4× faster high-dimensional sparse coarsening with 100% bit-exact parity:** Caches subspace projections, pre-lifted contrast bases, per-block projected scatter charts (updated algebraically via the parallel-axis theorem on merge), and packed dense scatter factors across CPU and GPU. Cuts 10,000 × 512 2-hot L4 wall time 2.36× (435.3 → 184.1 s mean across 6 seeds; seed 0: 370.7 → 152.1 s), 3-hot CPU fits from 10.4 to 8.2 s, and 5-hot CPU fits from 40.3 to 31.9 s while preserving bit-identical SHA-256 labels across all 17 open single-cell cohorts and all 9 real atlases below (0 accuracy or null changes).
- **Hard-8 GiB disk-backed streaming up to 150M+ rows on one L4 GPU:** Adds external key-run canonical ordering, bit-packed run indices, separated per-page lookup tables, disk-spilled component membership and label assembly, and cgroup-aware paged-child concurrency bounds. Verified inside a strict 8.0 GiB memory limit on a single L4 GPU for 40M × 50 connected (48.4 s, K = 1, 3.07 GiB peak host RAM) and 150M × 50 40-class grouped (1,054 s, exact K = 40, ARI = 1.000, 6.87 GiB peak host RAM) memory-mapped tables.
- **Exact quantile symmetry and complete open-17 rare-cell receipts:** Evaluates the native normal quantile symmetrically across both tails, refreshes CPU timings and human heart subsample K ranges (42–46) in `benchmarks/final_scorecard.json`, and confirms zero regressions across all 5 null classes and all 5 open-17 rare-cell cohorts (0.2% FACS 0.876, 0.5% FACS 0.965, PBMC 68k 0.414, Drosophila 57k 0.372, Mouse retina 0.236; mean 0.573).

### What's new in v0.17.0

- **Scale-free rare-population discovery (+14.6 pp Open17 rare F1, zero new constants):** Refines coarse pilot blocks via a self-stopping Dirichlet neighbor-copy risk sweep against the exact bivariate Gaussian copula, decouples the nuisance background onto the fixed pilot via an exact rank-2 Woodbury downdate, verifies sub-splits inside their pilot parent first, and weights separate-origin odds by conditional exit-destination probability.
- **Major real single-cell rare-cell wins with zero null regressions:** Across the 17 open single-cell benchmarks, mean rare-group F1 rises from 0.427 to 0.573: 0.2% spiked blood cells jump from 0.273 to 0.876, mouse retina rises from 0.143 to 0.236 (ARI 0.894 → 0.902), and Drosophila 57k rises from 0.338 to 0.372 (ARI 0.252 → 0.263), lifting overall open-17 composite from 0.773 to 0.783 and macro-F1 from 0.769 to 0.794 with zero per-dataset ARI drops and zero null regressions across all 5 null classes.
- **Real-atlas rare-F1 gains and honest full-sample ARI tradeoff:** Across the 9 atlases below, mean rare-group F1 rises from 0.531 to 0.558 (Hydra rare F1 jumps 0.563 → 0.728, Hydra ARI 0.645 → 0.660) and mean macro-F1 rises from 0.633 to 0.638. Mean full-sample ARI shifts from 0.533 to 0.523, driven by human heart full-sample ARI (0.256 → 0.163; 99%-subsample median is essentially flat at 0.164 → 0.162), human lung (0.484 → 0.472), and MNIST (0.918 → 0.913), while PBMC 3k (0.938), Fashion-MNIST (0.468), and human immune (0.427) hold parity.

### What's new in v0.16.1

- **Exact zero centered moments for singleton blocks:** Enforces algebraically zero centered second and fourth moments for single-observation blocks across CPU, GPU, and pure-Python fallback paths, eliminating floating-point roundoff infinities and warnings on rank-deficient sparse high-dimensional binary tables (curing all 11/11 NaN-triggered splits across 10,000 × 512 sparse binary grids to 0/18 with 0 warnings, and speeding up 10,000 × 512 3-hot CPU fits 2.52× from 32.70 s to 12.98 s).
- **Exact pure-Python fallback reach parity:** Sorts concatenated 1D projections before evaluating the unimodal half-variance cut inside the pure-Python fallback, restoring bit-identical Native GPU, Native CPU, and pure-Python fallback agreement on stretched binary depth nulls with zero changes across all 17 open single-cell benchmarks and all 9 real atlases.

### What's new in v0.16.0

- **3.15× cleaner multi-column discrete nulls (zero new constants):** Symmetric two-sided strip-unit leaving (`min(m_i, m_j) >= 0` using the existing `π²/3` ratio) drops equal-weight multi-column categorical splits from 41 to 13 of 144 (74 → 41 → 13 since v0.14.0), expanded tables 21 → 6/144, and ~4× on fresh grids (36 → 3/108).
- **Zero regressions across every real atlas & null:** Preserves identical accuracy across all 17 single-cell benchmarks (mean ARI 0.7539, NMI 0.7944, macro-F1 0.7694, rare F1 0.4268), all 9 main atlases below (mean ARI 0.5334), C. elegans (0.330 / 0.752 named), cones (764/1,000), rare spikes, and all 87 null checks (1/105 open, 0/60 Pearson, 0/30 CD14 u/s/raw).
- **Up to 2.85× faster on H100 & 2.29× on L4:** Batched GPU k-NN, cover, and diffusion cut H100 10M × 32 from 37.5 to 13.5 s (2.77×) and nested 10M from 44.5 to 15.6 s (2.85×) (median 1.73× across 10 H100 benchmarks, 1.33× across 30 L4 benchmarks).
- **Faster 100M single-L4 streaming:** Single-connected 100M × 50 drops 281.4 → 123.0 s (2.29×; host RAM 24.98 → 7.15 GiB, 3 reps), and 40-class 100M × 50 drops 540.3 → 261.3 s (2.07×, ARI 1.000, 1 run).
- **Exact parity across backends & storage layouts:** Verified bit-identical across 25/25 CPU vs. CUDA fits, 36/36 native vs. Python fallback fits, 1M-row in-core vs. original/sorted/shuffled memory-mapped fits, and 12-seed single-ULP scale shifts (`X * 0.1` vs. `X / 10.0`).

## Installation

```bash
pip install fissure-cluster
```

Native prebuilt wheels ship for Linux x86_64/aarch64 and macOS x86_64/arm64 with only `numpy` and `scipy` required (GPU acceleration loads CUDA dynamically when present; source builds require a C++20 compiler, and `pip install "fissure-cluster[fallback]"` installs the pure-Python Numba reference engine).

## Quick start

```python
import numpy as np
from fissure import Fissure

X = np.random.default_rng(0).standard_normal((5000, 50)).astype(np.float32)
model = Fissure().fit(X)
print(model.n_clusters_)          # 1 on a homogeneous cloud

# Inductive assignment (vote matrix) and out-of-distribution novelty on unseen points
probs, novelty = model.predict_proba(X[:100])
labels = probs.argmax(axis=1)
```

Scanpy / AnnData wrapper:

```python
import fissure.tl as ftl
ftl.fissure(adata, use_rep="X_pca")  # writes adata.obs["fissure"]
```

## Benchmarks (zero tuning, paired L4 GPU and 8-core CPU; H100 for 10M)

Paired timing and RSS rows below run v0.15.0 and v0.16.0 side-by-side in alternating order on identical containers (3 repetitions per row, exact `VmHWM` host memory), except the 20M and grouped 100M rows, which are single paired runs on one L4 GPU.

Same-container paired base timings reflect that container's exact CPU/GPU host and may differ slightly from standalone release-note numbers recorded on earlier hosts.

![FISSURE scaling and stability](docs/fig2_scaling_and_stability.png)

*Figure 2: FISSURE v0.16.0 GPU/CPU runtime and host-RAM scaling up to 100M cells, online inductive transfer, and subsample stability (Panels D and E display v0.16.0 benchmarks; current v0.20.0 measurements are reported in the tables and Known limitations below).*

### Native speed and host memory (v0.16.0 vs. v0.15.0, same-container paired)

| Benchmark | 8-core CPU wall (v0.15 → v0.16) | CPU peak RSS | L4 GPU wall (v0.15 → v0.16) | L4 host RSS | H100 GPU wall (v0.15 → v0.16) | H100 host RSS |
|---|---:|---:|---:|---:|---:|---:|
| PBMC 68k (68k × 50) | 2.59 → 2.58 s (1.00×) | 228 → 258 MB | 2.91 → 2.05 s (1.42×) | 412 → 516 MB | 1.76 → 1.26 s (1.40×) | 429 → 527 MB |
| MNIST (70k × 50) | 3.07 → 3.02 s (1.02×) | 239 → 267 MB | 3.21 → 2.27 s (1.41×) | 419 → 551 MB | 1.83 → 1.34 s (1.37×) | 441 → 562 MB |
| C. elegans packer (89k × 50) | 10.66 → 10.32 s (1.03×) | 235 → 271 MB | 9.90 → 5.59 s (1.77×) | 436 → 535 MB | 4.95 → 2.87 s (1.73×) | 438 → 547 MB |
| Human heart (60k × 50) | 3.23 → 3.24 s (1.00×) | 201 → 263 MB | 3.74 → 2.40 s (1.56×) | 387 → 480 MB | 1.87 → 1.38 s (1.36×) | 403 → 492 MB |
| Gaussian 68k × 1,152 | 29.4 → 28.1 s (1.05×) | 965 → 1258 MB | 20.2 → 23.6 s (0.85×) | 965 → 1360 MB | 10.6 → 10.3 s (1.02×) | 965 → 1406 MB |
| Wide 20.8k × 2,000 (rank-def.) | 11.8 → 12.0 s (0.98×) | 545 → 545 MB | — | — | — | — |
| NMF-20 3k × 2,000 (rank 20, f32) | 3.8 → 3.8 s (1.02×) | 308 → 281 MB | — | — | — | — |
| Varied-scale 3k × 2,000 (r50, f32) | 3.5 → 3.7 s (0.93×) | 281 → 283 MB | — | — | — | — |
| Duplicated-gene 8.8k × 2,000 (f32) | 3.6 → 3.3 s (1.08×) | 266 → 272 MB | — | — | — | — |
| Low-rank 8k × 2,000 (rank 50, f64) | 2.8 → 2.9 s (1.00×) | 348 → 353 MB | — | — | — | — |
| Null 1M × 32 | 11.45 → 11.45 s (1.00×) | 435 → 435 MB | 4.84 → 2.88 s (1.68×) | 560 → 599 MB | 2.79 → 1.61 s (1.74×) | 576 → 615 MB |
| Null 1M × 50 | 15.72 → 15.61 s (1.01×) | 641 → 641 MB | 6.04 → 3.57 s (1.69×) | 668 → 707 MB | — | — |
| Atlas 1M × 32 (20 classes) | 22.19 → 21.74 s (1.02×) | 565 → 565 MB | 22.40 → 11.58 s (1.93×) | 650 → 1010 MB | 11.85 → 5.24 s (2.26×) | 665 → 1507 MB |
| Grouped 1M × 50 (20 classes) | — | — | 25.47 → 14.01 s (1.82×) | 839 → 1065 MB | 13.29 → 6.19 s (2.15×) | 840 → 1511 MB |
| Atlas 10M × 32 (20 classes) | — | — | — | — | 37.5 → 13.5 s (2.77×) | 3807 → 3807 MB |
| Nested 10M × 32 (0.005% rare) | — | — | — | — | 44.5 → 15.6 s (2.85×) | 2399 → 3274 MB |
| Atlas 20M × 50 (40 classes, sep=18, mmap, 1 run) | — | — | 119.2 → 53.6 s (2.22×) | 1.80 → 3.47 GiB | — | — |
| Atlas 20M × 50 (40 classes, sep=3.5, mmap, 1 run) | — | — | 160.5 → 119.8 s (1.34×) | 1.84 → 3.50 GiB | — | — |
| Connected 100M × 50 (K=1, mmap, 3 reps) | — | — | 281.4 → 123.0 s (2.29×) | 24.98 → 7.15 GiB (3.50×) | — | — |
| Atlas 100M × 50 (40 classes, mmap, 1 run) | — | — | 540.3 → 261.3 s (2.07×) | 8.54 → 16.38 GiB | — | — |

### Null calibration (ground truth K = 1)

| Dataset | FISSURE v0.16.0 (L4 GPU / 8c CPU) | Leiden (1.0) | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (10k) | **1** (1.17s / 0.26s) | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic 50D Gaussian (10k) | **1** (0.49s / 0.24s) | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-tailed Student-t₄ 50D (10k) | **1** (0.53s / 0.28s) | 9 | 9 | 7 | 0 (100% noise) |
| 3D Swiss roll (15k) | **1** (0.85s / 0.54s) | 53 | 52 | 37 | 2 (8% noise) |
| Smooth trajectory (10k) | **1** (0.45s / 0.22s) | 10 | 10 | 10 | 3 (97% noise) |
| Curved uniform sheet (10k) | **1** (0.63s / 0.42s) | 12 | 10 | 12 | 4 (97% noise) |
| 1M-cell 32D Gaussian (1M) | **1** (1.61s H100, 0.91 GiB VRAM, 615 MB host) | — | — | — | — |

On broader adversarial null checks, FISSURE v0.16.0 returns 0/60 false splits on 10k-cell analytic Pearson-residual count nulls, 0/30 across unscaled log1p, scaled log1p, and raw-count CD14 Poisson depth nulls (11/30 on binary counts), 0/240 across four other pure FACS cell types, and 0/80 across Zeisel 10× depth ramps.

On published structureless suites, it returns 15/15 heavy-tailed skewed nulls up to 200k rows, 0/60 ring/Cauchy/banana nulls, 2/27 skewed nulls on seeds 0+ and 1/27 on seeds 7700+, 0/24 64–100D skewed nulls, 0/48 line-density nulls, 0/40 small-N nulls, 0/72 single-column one-hot nulls, and 13/144 published equal-weight multi-column categorical nulls.

It also passes 0/15 shuffled PBMC 68k, 7/7 disconnected stacks, and 30/30 trachea ionocyte refits (shuffled Zeisel shows 0/15 scaled and 1/15 unscaled false splits).

### Resolution limit and 3-level hierarchy

| Benchmark | Metric | FISSURE v0.16.0 (L4 GPU / 8c CPU) | Leiden (res=1.0) | Leiden (res=0.2) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| rare_extreme_50k (50k giant + five 0.05%–0.2% rare) | K / ARI / rare F1 / giant intact | **K=6, ARI 0.987, rF1 0.982, 100%** (1.16s / 1.74s) | K=11, ARI 0.006, rF1 0.939, 24% | K=6, ARI 0.990, rF1 0.986, 100% | K=13, ARI 0.004 | K=2, ARI -0.001 (71% noise) |
| multiscale_imbalanced_40k (200× imbalance, 3 levels) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=26, 1.89s / 1.27s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |
| hierarchical_tree_30k (3 → 12 → 60 nested) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=60, 2.22s / 1.16s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |

### Real high-dimensional and single-cell atlases

Datasets marked † were held out in v0.1.0 (candidates in later releases were evaluated on them before locking); baseline accuracy and timings are read programmatically from [benchmarks/final_scorecard.json](benchmarks/final_scorecard.json), and FISSURE v0.23.0 accuracy and warm-cache 8-core CPU pure-`fit()` timings below are recorded in `readme9_v0230`.

| Dataset (N, true K) | FISSURE v0.23.0 (8c CPU) | Leiden (res=1.0) | Leiden sweep (0.2–5.0) ARI | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| MNIST digits (70,000, 10) | K=10, ARI 0.919, NMI 0.906 (5.91s) | K=13, ARI 0.850, NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| Fashion-MNIST (70,000, 10) | K=11, ARI 0.445, NMI 0.659 (6.80s) | K=23, ARI 0.387, NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| Human immune (33,506, 16) | K=41, ARI 0.437, NMI 0.696, rF1 0.728 (3.52s) | K=39, ARI 0.282, NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| Human heart (60,668, 66) | K=58, ARI 0.234, NMI 0.600, rF1 0.302 (6.78s) | K=43, ARI 0.081, NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| Hydra atlas (22,707, 38) | K=32, ARI 0.656, NMI 0.836, rF1 0.607 (2.76s) | K=37, ARI 0.611, NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| Human pancreas † (16,382, 14) | K=39, ARI 0.416, NMI 0.694, rF1 0.433 (2.07s) | K=31, ARI 0.296, NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| Human lung † (32,472, 17) | K=45, ARI 0.552, NMI 0.743, rF1 0.804 (4.14s) | K=41, ARI 0.427, NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| PBMC 3k † (2,638, 8) | K=8, ARI 0.938, NMI 0.919, rF1 0.929 (0.17s) | K=8, ARI 0.928, NMI 0.901, rF1 0.929 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| Paul15 myeloid † (2,730, 19) | K=4, ARI 0.170, NMI 0.427, rF1 0.022 (0.21s) | K=10, ARI 0.365, NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

### Megascale (H100 / L4 GPU) and online prediction (L4 GPU, FISSURE v0.16.0)

| Task | Result | Time | Memory |
|---|---|---:|---:|
| 1,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000; 3/3 runs bit-identical | 5.24 s | 1.51 GiB VRAM |
| 10,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 | 13.51 s | 2.34 GiB VRAM |
| 10,000,000 × 32, 20 disconnected organs w/ 24 nested subtypes (0.005% rare) | K = 23, macro-F1 0.961, rare F1 0.927 | 15.59 s | 2.27 GiB VRAM |
| 100,000,000 × 50, single-connected cloud (mmap L4, 3 reps) | K = 1 | 123.0 s | 7.15 GiB host, 20.84 GiB VRAM |
| 100,000,000 × 50, 40 classes (mmap L4, 1 run) | K = 40, ARI 1.000 | 261.3 s | 16.38 GiB host, 11.34 GiB VRAM |
| `predict()` on MNIST, 11,211 unseen cells | 93,713 cells/s; test ARI 0.953; OOD AUROC 0.949 | 0.120 s | — |
| `predict()` on Hydra, 4,348 unseen cells | 48,694 cells/s; test ARI 0.578; OOD AUROC 0.964 | 0.089 s | — |

## Native `.pbx` (`PBX1 v1`) Ingestion & CLI

FISSURE ingests Panbiota `.pbx` (`PBX1 v1`) cell files and HTTP(S) Range URLs directly with **zero new mandatory dependencies** (pure Python stdlib `zlib` + `numpy`, using optional `zstandard` / `panbiota_atlas` when installed and falling back automatically to bit-identical deflate-raw gene shards with full header, directory, block, and shard CRC-32 and bounds verification):

```python
import fissure
from fissure import Fissure, read_pbx

# Direct fit / predict / predict_proba on a local .pbx path or HTTP(S) Range URL
# (auto-selects dense `latent` when present, else float32 CSR `counts`)
model = Fissure().fit("sample.pbx")
labels = model.predict("query.pbx")
probs, novelty = model.predict_proba("https://example.org/query.pbx")

# Scanpy-style AnnData interface (preserves cell/* obs columns & gene/svg categories)
adata = fissure.tl.fissure("sample.pbx")
adata_q = fissure.tl.predict("query.pbx", adata)

# Inspect cell/* metadata, gene/svg categories, and counts without anndata
data = read_pbx("sample.pbx")
```

Command-line interface (`fissure`, installed via `[project.scripts]`):

```bash
fissure sample.pbx -o labels.tsv
fissure query.pbx --predict-ref sample.pbx -o predictions.tsv
fissure sample.pbx --rep counts -o labels_counts.tsv
```

- **Automatic representation & gene-aligned transfer:** When a `.pbx` contains a `latent` block, `rep="auto"` clusters it directly and allows same-file or matching explicit `shared_basis_id` transfer while loudly refusing unaligned cross-file per-file `latent` transfer (`ValueError`). When a `.pbx` has no `latent` block (or `--rep counts` is passed) and `n_features > 50`, FISSURE automatically runs deterministic pure-`numpy`/`scipy` `normalize_total(1e4) -> log1p -> HVG(<=2000) -> PCA(<=50)` (or finite-mean `NaN` imputation + `HVG -> PCA` for float/proteomics matrices) and aligns cross-file queries strictly by gene name (`ValueError` on zero overlap).

## Known limitations (v0.24.0)

- **Ultra-rare dense-atlas subtypes & closely related OOD pairs:** Real 0.2% blood-cell spikes reach 0.88 rare-group F1 (up from 0.27 in v0.16.1; 0.97 at 0.5%), while densely overlapping multi-lineage atlases (retina 0.31, Drosophila 0.42 — up from 0.23 and 0.38 in v0.19.2) still leave rare-subtype headroom; OOD novelty AUROC is 0.970 on Hydra (last-2; 0.837 across 5 splits), 0.940 on MNIST (4-split mean; 0.954 on 2-digit holdout), 0.753 on Human lung, 0.927 on Immune 33k, and 0.850 averaged across five closely related blood-subtype pairs.
- **GPU VRAM & host page-cache RSS:** GPU-resident caching speeds up large fits up to 2.85× at higher VRAM (0.58–2.34 GiB at 1M–10M; 11.34 GiB grouped and 20.84 GiB connected at 100M on an L4). On 32 GiB hosts, mapped page-cache RSS rises on grouped 20M/100M (3.47/16.38 GiB) and is reclaimed automatically under tighter RAM limits (verified on 40M × 50 in v0.23.0 at 2.73 GiB host VmHWM / 8.54 GiB GPU-cached VRAM in 50.85 s inside a hard 8 GiB host cgroup; set `FISSURE_NO_MALLOPT=1` to disable library-load glibc `mallopt(4 MiB)`).
- **Temporary spill on 100M mapped tables:** `CachedRanges` caches up to half of free GPU memory (~11 GiB on an L4); on 100M mapped tables (connected or grouped), overflow pages spill to a temporary file in `TMPDIR` (interleaved grouped tables also stage components), all unlinked on exit.
- **Discrete, binary-count, skewed starburst, small-curve & raw FACS cohorts:** In v0.20.0, equal-cardinality (0/24 spot; 0/252 2k expanded) and unequal-cardinality (0/42) multi-column categorical products, uneven-rate independent Bernoulli tables (0/18), and scaled 15-seed gene-shuffled mouse cortex count-PCA (0/15) return zero false splits; unscaled gene-shuffled mouse cortex (dominated by one bimodal gene variance) splits in 1/15 seeds on the v0.20.0 benchmark harness (down from 6/15 in v0.16.0; an extended v0.21.0 5-class diagnostic recipe yields identical rates on v0.20.1 and v0.21.0: 9/15 unscaled, 0/15 scaled, 25/121 curves); in v0.21.0, the expanded 140-table heavy-skew stress sweep (`Gamma(0.22/0.3/0.5)`, `Weibull(0.7)`, `LogNormal(1.5)` across 15k–100k rows) drops from 7/140 to **0/140** false splits (and `skewed_50d` drops 1/18 to **0/18**); sparse `k-of-n` stays 0/36 (0/138 expanded) and small-N/D 2-hot `k-of-n` drops 14x (14/30 to 1/30). Binary CD14 stays 0/10 (0/40 across all four views), and 50D smooth trajectories at 5,000 rows stay 0/10 (1,200 rows 0/10, 600 rows 1/10, 300 rows 3/10). Heavy-skewed 50D coordinate-maximum starburst clouds (40k/200k Gamma 0.3 / Weibull 0.7) drop from 7/18 to 0/18 (40k x 32 Gamma 0.22 drops 2/3 to 0/3; 40k x 50 LogNormal 1.5 drops 2/3 to 0/3). Raw FACS-sorted Zheng PBMC/Jurkat cohorts split in 7 of 8 runs because they contain independently verified biological subpopulations (plasma, cDC1, T, NK, and memory B cells), whereas depth-preserving Poisson redraws across all five FACS cell types remain 0/24.
- **Equidistant many-group mixtures:** On synthetic high-dimensional simplex mixtures where all K groups are strictly equidistant (K=20/40 in D=80 at 6 SD, or K=20 in D=40 at 5 SD), FISSURE can under-split to K=1 because pairwise contrasts lack a shared low-dimensional cluster geometry relative to isotropic scatter.
- **Real-atlas tradeoffs in v0.19.0:** Full-dataset human heart ARI recovers to 0.235 (K = 54, rare F1 0.302, up from 0.276 in v0.18.0), matching its 99%-subsample median ARI (0.235, K = 52–57, 0 collapses). Across the 9 README atlases, mean ARI rises 0.523 to 0.530 while mean NMI shifts 0.725 to 0.720 (Paul15 0.510 to 0.427) and mean rare-group F1 shifts 0.558 to 0.546 (Hydra 0.728 to 0.607, Lung stays 0.804); on the 17-cohort open suite, Drosophila 57k ARI shifts 0.263 to 0.219 alongside higher Drosophila rare-group F1 (0.372 to 0.379) and higher 17-set mean ARI (0.757 to 0.766).
- **Open sensitive constants (9):** Fresh 0.5×/2× sweeps confirm nine sensitive analytical factors (unchanged in v0.23.0 — zero new sensitive constants) (the eight carried from v0.19.2 — prior `0.25 * rank`, distance `0.25 * rank`, Fisher innovation `0.5`, strip-mass factor `3`, scale affinity `0.5 * rank`, exit-variance factor `2`, level half-distance `0.25`, and the exact 2-endpoint Dümbgen–Walther scan penalty factor `2.0` in `csrc/unimodal.hpp` — plus the intra-component `grain()` midpoint factor `0.5` in `src/fissure/_parts.py`, sibling of `level()` `0.25`; the second look's `worth()` spread factor `2.0` is flat across 0.5× and 2×).

<details>
<summary>Fixed internal constants and modeling choices</summary>

FISSURE exposes zero user-facing clustering hyperparameters, but its analytical score retains fixed internal dimensionless constants documented in [METHOD.md](METHOD.md).

Nine dimensionless analytical factors (`0.25 * rank` prior, `0.25 * rank` distance, `0.5` Fisher innovation, strip-mass `3`, `0.5 * rank` scale affinity, exit-variance `2`, `0.25` level half-distance, `0.5` intra-component `grain()` midpoint factor, and the `2.0` 2-endpoint Dümbgen–Walther scan factor in `csrc/unimodal.hpp`) are sensitive under 0.5×/2× sweeps and remain open canonicalization targets.

</details>

## License and citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
