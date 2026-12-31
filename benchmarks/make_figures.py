#!/usr/bin/env python
"""Draw Figure 1 of the README. make_fig2.py draws Figure 2.

    python benchmarks/make_figures.py                 # writes docs/fig1_benchmark_overview.png

Nothing is typed in by hand. Numbers come from two files next to this script:

* final_scorecard.json   FISSURE results of this release, fitted on the CPU, and the counts of panel B, which
                         false_splits.py makes. If the metrics file of the release is found (--metrics), a result
                         given in both must be the same. Every block shown must have been run on this release.
* baselines_dev.json     Leiden, Louvain, PhenoGraph and HDBSCAN on the same inputs

Each panel title is a statement about the data, so each is checked with claim() before it is drawn:
if new numbers make a title untrue the script stops instead of drawing it.
"""
import argparse
import json
import os
from decimal import ROUND_HALF_UP, Decimal

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))

# One colour per meaning, distinguishable with colour-vision deficiency and paired with a marker shape.
NAVY, GOLD, GOLD_INK = "#2E3B8E", "#E6A020", "#8F5A00"
GREY, LIGHT, INK, SOFT, CRIMSON, BAND = "#7A7A7A", "#D5D8DE", "#222222", "#555555", "#B8322A", "#F3F4F7"

FACES = ["Liberation Sans", "Arial", "Helvetica"]           # same widths, so the layout holds in each of them

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": FACES,
    "font.size": 7, "axes.labelsize": 7.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "axes.linewidth": 0.7, "axes.edgecolor": "#2A2A2A", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})


# ------------------------------------------------------------------ what the plates show
METHODS = [("FISSURE", None), ("Leiden\n(default)", "leiden_res_1.0"), ("Leiden\n(res. 0.2)", "leiden_res_0.2"),
           ("Louvain", "louvain"), ("Pheno-\nGraph", "phenograph"), ("HDBSCAN", "hdbscan_15")]
RESOLUTIONS = ["0.2", "0.5", "1.0", "2.0", "5.0"]

STRUCTURELESS = [("null_iso_gauss_10k", "Round Gaussian"), ("null_aniso_gauss_10k", "Stretched Gaussian"),
                 ("null_student_t_10k", "Heavy-tailed cloud"), ("null_swiss_roll_3d_15k", "Swiss roll"),
                 ("null_smooth_traj_10k", "Smooth trajectory"), ("null_uniform_sheet_10k", "Curved sheet"),
                 ("null_1M_32d", "Gaussian, 1M points")]

# (row label, sets of false_splits.py that it adds up)
FALSE_SPLITS = [
    ("Cell counts that differ only in depth", ()),
    ("Monocytes, log counts", ("monocytes log",)),
    ("Monocytes, log counts, scaled", ("monocytes log scaled",)),
    ("Monocytes, raw counts", ("monocytes raw",)),
    ("Monocytes, on/off counts", ("monocytes on/off",)),
    ("Four other blood cell types", ("other blood",)),
    ("Five types, Pearson residuals", ("pearson blood",)),
    ("10k cells, Pearson residuals", ("pearson 10k, genes in 3 cells",)),
    ("Same, genes in 50 or more cells", ("pearson 10k, genes in 50 cells",)),
    ("Random tables of 0s and 1s", ()),
    ("Several categorical columns", ("categorical columns",)),
    ("Several columns, second set", ("categorical columns, second set",)),
    ("One categorical column", ("one categorical column",)),
    ("Fixed number of 1s per row", ("fixed number of ones",)),
    ("Real counts, each gene shuffled", ()),
    ("Blood cells, 5k\u201335k", ("shuffled zheng2017_pbmc68k",)),
    ("Mouse cortex, 5k\u201335k", ("shuffled zeisel2015_cortex",)),
    ("Mouse cortex, 3k", ("shuffled in place",)),
    ("Skewed clouds, 70k\u2013400k points", ()),
    ("Nine skewed shapes", ("skewed",)),
]

LABELLED = [("mnist_70k", "MNIST", False), ("fmnist_70k", "Fashion-MNIST", False),
            ("heart_60k", "Human heart", False), ("immune_33k", "Human immune", False), ("hydra_22k", "Hydra", False),
            ("human_lung", "Human lung", True), ("human_pancreas", "Human pancreas", True),
            ("paul15", "Blood progenitors", True), ("pbmc3k", "PBMC 3k", True)]

SPIKED = [("zheng_facs_rare_0p5pct", "Blood, spiked at 0.5%"), ("zheng_facs_rare_0p2pct", "Blood, spiked at 0.2%")]
DENSE = [("davie2018_drosophila_57k", "Fly brain atlas"), ("zheng2017_pbmc68k", "Blood atlas"), ("macosko2015_retina", "Mouse retina atlas")]
# Scorecard blocks behind the panels.
PLATE1 = ("dev_fissure_cpu", "blind_holdout.fissure_cpu", "hierarchy_consistency", "megascale_gpu.null_1M_32d",
          "megascale.atlas_1M_20cls_rare", "megascale.atlas_10M_20cls_rare", "external_validation.trachea_gse103354", "false_splits")


# ------------------------------------------------------------------ numbers
def claim(ok, text):
    """A title must be true of the numbers drawn under it."""
    if not ok:
        raise SystemExit(f"This statement no longer holds, reword it: {text}")
    return text


def open_suite(score):
    """This release and the one before it on the 17 open single-cell sets: (rare-type F1, the same, earlier release).

    The scorecard keeps each release under a key that names it. The rare_5sets are the five of the 17 sets that have
    cell types under 1% of the cells.
    """
    names = sorted((k for k, v in score.items() if k.startswith("open17_v") and "rare_5sets" in v),
                   key=lambda k: int(k[len("open17_v"):]))
    at = names.index("open17_v" + score["version"].replace(".", ""))
    d = names[at - 1][len("open17_v"):]
    return score[names[at]]["rare_5sets"], score[names[at - 1]]["rare_5sets"], f"{d[0]}.{d[1:-1]}.{d[-1]}"


def agree(score, base, table):
    """Stop if a result is given in both files and differs."""
    value, mine = {m["name"]: m["head"] for m in table["metrics"]}, {}
    value.update({"earlier." + m["name"]: m["base"] for m in table["metrics"]})
    if "v" + score["version"] not in (table.get("tag"), table.get("version")):
        raise SystemExit("The metrics file and final_scorecard.json are from different versions")
    rare, before, version = open_suite(score)
    if version != table["base_version"]:
        raise SystemExit(f"Panel D compares with v{version}, the metrics file with v{table['base_version']}")
    for lead, sets in (("", rare), ("earlier.", before)):
        mine.update({f"{lead}open17.{k}.rare_f1": v for k, v in sets.items()})
        mine[lead + "open17.mean_rare_f1"] = float(np.mean(list(sets.values())))
    for q in ("ari", "nmi", "rare_f1"):
        got = [results(score, base, key)[1]["fissure"].get(q) for key, _, _ in LABELLED]
        mine[f"readme9.mean_{q}"] = float(np.mean([v for v in got if v is not None]))
    for key, _, _ in LABELLED:
        r = results(score, base, key)[1]["fissure"]
        mine.update({f"readme.real.{key}.{q}": r[q] for q in ("ari", "nmi", "rare_f1") if q in r})
    for key, _ in STRUCTURELESS:
        mine[f"readme.null.{key}.k"] = structureless(score, key)
    mine["scale.null_1m_x_32_K"] = structureless(score, "null_1M_32d")
    mine["scale.atlas_1m_20cls_rare_ari"] = score["megascale"]["atlas_1M_20cls_rare"]["ari"]
    mine["readme.res.rare_extreme_50k.rare_f1"] = score["dev_fissure_cpu"]["rare_extreme_50k"]["rare_f1"]
    for key, r in score["hierarchy_consistency"].items():
        mine.update({f"readme.hier.{key}.{lv}_ari": r[lv + "_ari"] for lv in ("super", "mid", "leaf")})
    mine.update({f"external.trachea.{q}": score["external_validation"]["trachea_gse103354"][q]
                 for q in ("tuft_f1", "neuroendocrine_f1", "ionocyte_f1")})
    for key in ("atlas_1M_20cls_rare", "atlas_10M_20cls_rare"):
        mine[f"readme.{key}.rare_f1"] = score["megascale"][key]["rare_f1"]
    wrong = [f"{k}: {v} and {value[k]}" for k, v in mine.items() if k in value and abs(v - value[k]) > 5e-5]
    if wrong:
        raise SystemExit("final_scorecard.json and the metrics file disagree: " + "; ".join(wrong))


def load(metrics=None):
    def read(name):
        with open(os.path.join(HERE, name)) as f:
            return json.load(f)
    score, base = read("final_scorecard.json"), read("baselines_dev.json")
    places = [os.path.join(p, "v" + score["version"].replace(".", "") + "_bench.json") for p in (HERE, os.path.join(HERE, "..", ".."))]
    path = metrics or next((p for p in places if os.path.exists(p)), None)
    if path:
        with open(path) as f:
            agree(score, base, json.load(f))
    return score, base


def results(score, base, key):
    """(number of points, {method: result}) for one input; ours is 'fissure', fitted on the CPU."""
    if key in score["blind_holdout"]:
        n, m = score["blind_holdout"][key]["N"], dict(score["blind_holdout"][key]["methods"])
        m["fissure"] = m["fissure_cpu"]
        return n, m
    return base[key]["N"], {**base[key]["methods"], "fissure": score["dev_fissure_cpu"][key]}


def structureless(score, key):
    """Clusters FISSURE reports on one input without structure."""
    return score["megascale_gpu"][key]["k_pred"] if key == "null_1M_32d" else score["dev_fissure_cpu"][key]["k_pred"]


def fix(x, places):
    """Round half up on the value as written, so 0.4265 reads 0.427 here as in the README."""
    return f"{Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP):,}"


def short(n):
    """2,638 -> 2.6k, 70,000 -> 70k, 10,000,000 -> 10M"""
    return f"{n / 1e6:.0f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 9950 else f"{n / 1e3:.1f}k"


# ------------------------------------------------------------------ drawing helpers
class Plate:
    """A page addressed in inches from its top left corner."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width, height))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)

    def text(self, x, y, s, **kw):
        kw = {"va": "baseline", "fontsize": 6.8, **kw}
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def title(self, x, y, letter, s, sub=None):
        self.text(x, y, letter, fontsize=11.5, fontweight="bold", color="#111111")
        self.text(x + 0.19, y, s, fontsize=8.4)
        if sub:
            self.text(x + 0.19, y + 0.145, sub, color=SOFT)

    def save(self, path):
        self.fig.savefig(path, dpi=300)
        plt.close(self.fig)


def bare(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def rows_axis(ax, n, labels, size=6.8):
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n), labels, fontsize=size)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


# ------------------------------------------------------------------ plate 1
def plate1(S, B, path):
    P = Plate(7.6, 9.78)
    for block in PLATE1:
        claim(S["accuracy_measured_on"][block] == S["version"], f"{block} was run on v{S['version']}")

    # A: structureless inputs
    P.title(0.08, 0.2, "A", claim(all(
        structureless(S, k) == 1 for k, _ in STRUCTURELESS),
        "One cluster where there is no structure"), "Number of clusters reported; the right answer is 1")
    nr, nc = len(STRUCTURELESS), len(METHODS)
    ax = P.ax(1.17, 0.72, 2.6, 2.15)
    bare(ax); ax.set_xlim(0, nc); ax.set_ylim(nr, 0)
    ax.set_yticks(np.arange(nr) + 0.5, [r[1] for r in STRUCTURELESS])
    ax.set_xticks(np.arange(nc) + 0.5, [m[0] for m in METHODS], linespacing=1.15, fontsize=6.5)
    ax.xaxis.tick_top(); ax.tick_params(axis="x", pad=2)
    ax.get_xticklabels()[0].set(color=NAVY, fontweight="bold")
    for i, (key, _) in enumerate(STRUCTURELESS):
        for j, (_, m) in enumerate(METHODS):
            r = {"k_pred": structureless(S, key)} if m is None else B.get(key, {}).get("methods", {}).get(m)
            if r is None:
                face, txt, ink = "#FAFAFA", "\u2013", SOFT
            elif r.get("noise_frac", 0) >= 0.5:
                face, txt, ink = "#E3E5E9", f"{100 * r['noise_frac']:.0f}%", "#444444"
            elif r["k_pred"] == 1:
                face, txt, ink = NAVY, "1", "white"
            else:
                t = min(1.0, np.log10(r["k_pred"]) / np.log10(60))
                face = tuple(np.array([1.0, 0.95, 0.86]) * (1 - t) + np.array([0.90, 0.63, 0.13]) * t)
                txt, ink = str(r["k_pred"]), "#3A2500"
            ax.add_patch(Rectangle((j + 0.03, i + 0.05), 0.94, 0.90, fc=face, ec="none"))
            ax.text(j + 0.5, i + 0.52, txt, ha="center", va="center", fontsize=6.8 if "%" in txt else 7.4, color=ink)
    P.text(1.17, 3.02, "Navy: correct.  Grey %: points left unassigned.  \u2013: not run", color=SOFT)

    # B: false splits, this release beside two earlier ones on the same tables
    versions, counts = S["false_splits"]["versions"], S["false_splits"]["sets"]
    claim(versions[-1] == S["version"] and sorted(k for _, ks in FALSE_SPLITS for k in ks) == sorted(counts), "panel B shows every set, on this release")
    vals = [(lab, sum(counts[k]["runs"] for k in ks), [sum(counts[k]["split"][v] for k in ks) for v in range(3)] if ks else None) for lab, ks in FALSE_SPLITS]
    split, runs = [sum(v[c] for _, _, v in vals if v) for c in range(3)], sum(n for _, n, _ in vals)
    P.title(4.02, 0.2, "B", claim(split[2] < split[0], f"{split[2]} of {runs:,} tables without groups are split"),
            "Runs that split data with nothing to find (lower is better)")
    bx, bw = 5.48, 0.8
    ax = P.ax(bx, 0.72, bw, 2.15)
    ax.set_xlim(-5, 105); ax.set_ylim(len(vals) - 0.4, -0.6)
    ax.spines["left"].set_visible(False); ax.set_yticks([])
    looks = [dict(ms=3.0, mfc="#B9BDC6", mec="#B9BDC6"), dict(ms=4.6, mfc="white", mec=GREY, mew=0.9), dict(ms=4.8, mfc=NAVY, mec="white", mew=0.5)]
    inks = ["#6B6F78", SOFT, NAVY]
    at = [13, 35, 57, 78]                                  # columns of numbers, in points right of the axis
    side = dict(xycoords=("axes fraction", "data"), textcoords="offset points", fontsize=6.8, annotation_clip=False)
    for c, (x, look) in enumerate(zip(at, looks)):
        ax.annotate("v" + versions[c][:-2], (1, -1.55), xytext=(x, 0), ha="center", va="center_baseline",
                    color=inks[c], fontweight="bold" if c == 2 else "normal", **side)
        P.fig.add_artist(Line2D([(bx + bw + x / 72) / P.w], [1 - 0.475 / P.h], marker="o", ls="", **look))
    ax.annotate("runs", (1, -1.55), xytext=(at[3], 0), ha="center", va="center_baseline", color=SOFT, **side)
    for i, (lab, n, v) in enumerate(vals):
        if v is None:
            ax.annotate(lab, (0, i), xytext=(-101, 0), fontweight="bold", va="center_baseline", color="#444444", **side)
            continue
        ax.annotate(lab, (0, i), xytext=(-4, 0), ha="right", va="center_baseline", **side)
        lo, hi = (100 * x for x in wilson(v[2], n))
        ax.plot([0, 100], [i, i], color="#ECEDF0", lw=0.6, zorder=0)
        ax.plot([lo, hi], [i, i], color=NAVY, lw=2.6, alpha=0.28, solid_capstyle="butt", zorder=1)
        shown = [100 * x / n for x in v]
        ax.plot([min(shown), max(shown)], [i, i], color=GREY, lw=0.8, zorder=2)
        for c, look in enumerate(looks):
            if c == 2 or v[c] != v[2]:
                ax.plot(100 * v[c] / n, i, "o", zorder=3 + c, clip_on=False, **look)
            ax.annotate(f"{v[c]}", (1, i), xytext=(at[c], 0), ha="center", va="center_baseline",
                        color=inks[c], fontweight="bold" if c == 2 else "normal", **side)
        ax.annotate(f"{n}", (1, i), xytext=(at[3], 0), ha="center", va="center_baseline", color=SOFT, **side)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"]); ax.tick_params(axis="x", pad=2)
    ax.set_xlabel("False splits (% of runs)", labelpad=2)
    P.text(4.08, 3.29, f"Pale bar: 95% interval for v{S['version'][:-2]}.  The three versions got the same tables.", color=SOFT)

    # C: one big population beside five rare ones
    key = "rare_extreme_50k"
    n, R = results(S, B, key)
    F = R["fissure"]
    y0, tall = 3.68, 1.89                                  # top of the row, height of the axes of C and D
    P.title(0.08, y0, "C", claim(F["giant_dom"] > 0.999 and F["rare_f1"] > 0.95 and R["leiden_res_1.0"]["giant_dom_frac"] < 0.5,
                                 "Rare groups found, big one intact"), f"{n:,} points: one big group, five of 0.05\u20130.2%")
    ax = P.ax(0.55, y0 + 0.3, 1.82, tall)
    path_ = [R[f"leiden_res_{r}"] for r in RESOLUTIONS]
    ax.plot([100 * r["giant_dom_frac"] for r in path_], [r["rare_f1"] for r in path_], "-", color=GOLD, lw=1.2, zorder=2)
    for r, res in zip(path_, RESOLUTIONS):
        x, y = 100 * r["giant_dom_frac"], r["rare_f1"]
        ax.plot(x, y, "o", ms=4.6, mfc=GOLD, mec="white", mew=0.5, zorder=6, clip_on=False)   # above FISSURE, so a tie shows
        ax.annotate(res.replace(".0", ""), (x, y), xytext=(0, -12 if res == "0.2" else -10), textcoords="offset points",
                    fontsize=6.8, color=GOLD_INK, ha="center")
    for m, mk, lab, off in (("louvain", "o", "Louvain", (-1, 6, "center")), ("hdbscan_15", "D", "HDBSCAN", (0, 7, "center"))):
        x, y = 100 * R[m]["giant_dom_frac"], R[m]["rare_f1"]
        ax.plot(x, y, mk, ms=4.2, mfc="white" if mk == "D" else GREY, mec=GREY, mew=0.9, zorder=3)
        ax.annotate(lab, (x, y), xytext=off[:2], textcoords="offset points", fontsize=6.8, color=SOFT, ha=off[2])
    ax.plot(100 * F["giant_dom"], F["rare_f1"], "o", ms=9.5, mfc=NAVY, mec="white", mew=0.7, zorder=5, clip_on=False)
    ax.annotate("FISSURE", (100 * F["giant_dom"], F["rare_f1"]), xytext=(5, 8), textcoords="offset points", fontsize=7.2, color=NAVY,
                fontweight="bold", ha="right", annotation_clip=False)
    ax.text(30, 0.66, "Leiden, by resolution", fontsize=6.8, color=GOLD_INK)
    ax.set_xlim(-3, 104); ax.set_ylim(0, 1.09)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("Big group kept in one cluster"); ax.set_ylabel("Rare-group F1 (1 = perfect)", labelpad=2)

    # D: rare groups in simulated and real data
    X, M, (rare, earlier, before) = S["external_validation"]["trachea_gse103354"], S["megascale"], open_suite(S)
    rows = [("Simulated", None),
            ("0.05% of 1M points", M["atlas_1M_20cls_rare"]["rare_f1"]),
            ("0.05% of 10M points", M["atlas_10M_20cls_rare"]["rare_f1"]),
            ("Five groups in panel C", F["rare_f1"]),
            ("Mouse airway cells", None),
            ("Tuft", X["tuft_f1"]), ("Neuroendocrine", X["neuroendocrine_f1"]), ("Ionocytes", X["ionocyte_f1"]),
            ("Five single-cell datasets", None),
            *((lab, rare[k]) for k, lab in SPIKED + DENSE)]
    wide, top = 0.92, 1.03                                 # inches across and the last score of the axes below
    # An open circle shows the earlier release where it can be seen: a move of under 1 point stays under the new dot.
    seen = lambda a, b: abs(a - b) / top * wide * 72 >= 1
    was = {lab: earlier[k] for k, lab in SPIKED + DENSE if seen(earlier[k], rare[k])}
    f1 = [v for _, v in rows if v is not None]
    P.title(2.72, y0, "D", claim(all((v > 0.75) != (v < 0.5) for v in f1) and sorted(rare) == sorted(k for k, _ in SPIKED + DENSE),
                                 f"Rare groups recovered in {sum(v > 0.75 for v in f1)} of {len(f1)} tests"),
            "Recovered: F1 score above 0.75" + (f".  Open circle: v{before[:-2]}" if was else ""))
    mean, mean_was = (float(np.mean(list(r.values()))) for r in (rare, earlier))
    rows.append(("Mean of the five", mean))
    if seen(mean_was, mean):
        was[rows[-1][0]] = mean_was
    ax = P.ax(4.0, y0 + 0.3, wide, tall)
    rows_axis(ax, len(rows), [r[0] if r[1] is not None else "" for r in rows])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.plot([-1.232, 1.36], [len(rows) - 1.5] * 2, transform=ax.get_yaxis_transform(), color="#2A2A2A", lw=0.5, clip_on=False)
    for i, (lab, v) in enumerate(rows):
        if v is None:
            ax.annotate(lab, (0, i), xycoords=("axes fraction", "data"), xytext=(-81.6, -1), textcoords="offset points",
                        fontsize=6.8, fontweight="bold", va="center", color="#444444", annotation_clip=False)
            continue
        last = i == len(rows) - 1
        c = CRIMSON if v < 0.5 else NAVY
        ax.plot([0, v], [i, i], color=c, lw=1.6, alpha=0.35, solid_capstyle="butt")
        if lab in was:
            ax.plot(was[lab], i, "o", ms=4.6, mfc="white", mec=GREY, mew=0.9, zorder=3)
        ax.plot(v, i, "o", ms=4.8, mfc=c, mec="white", mew=0.5, clip_on=False, zorder=4)
        ax.annotate(fix(v, 3 if last else 2), (1, i), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                    fontsize=6.8, va="center_baseline", color=c, fontweight="bold" if last else "normal", annotation_clip=False)
    ax.set_xlim(0, top); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_xlabel("F1 score (1 = perfect)", labelpad=2)
    dense = [lab for _, lab in DENSE]
    P.text(2.866, y0 + 0.3 + tall + 0.44, claim(len(dense) == 3 and all((v < 0.5) == (lab in dense) for lab, v in rows if v is not None),
                                               "Red: below 0.5, all three inside dense atlases"), color=SOFT)

    # E: three nested levels from one fit
    H = S["hierarchy_consistency"]
    sets = [("hierarchical_tree_30k", "Nested tree"), ("multiscale_imbalanced_40k", "Unequal group sizes")]
    levels = [("super", "Coarse", "#2E3B8E"), ("mid", "Middle", "#6573BE"), ("leaf", "Fine", "#A3ADDC")]
    P.title(5.34, y0, "E", claim(all(H[k][lv + "_ari"] == 1.0 for k, _ in sets for lv, _, _ in levels),
                                 "One fit, three exact levels"), "Each block is one group recovered")
    ax = P.ax(5.84, y0 + 0.3, 1.12, tall - 0.33)
    bare(ax); ax.set_xticks([]); ax.set_xlim(0, 1); ax.set_ylim(8.05, -0.6)
    ticks, names, y = [], [], 0
    for k, lab in sets:
        ax.annotate(f"{lab}, {short(B[k]['N'])} points", (0, y), xytext=(-31, 0), textcoords="offset points", fontsize=6.8,
                    fontweight="bold", color="#444444", va="center", annotation_clip=False)
        for lv, nm, col in levels:
            y += 1
            g = H[k][lv + "_K"]
            gap = 0.0045
            for q in range(g):
                ax.add_patch(Rectangle((q / g + gap / 2, y - 0.36), 1 / g - gap, 0.72, fc=col, ec="none"))
            ticks.append(y); names.append(nm)
            ax.annotate(f"{g} groups", (1, y), xytext=(4, 0), textcoords="offset points", fontsize=6.8, va="center_baseline", color=NAVY,
                        annotation_clip=False)
        y += 1.25
    ax.set_yticks(ticks, names)
    flat = [B[k]["methods"][m]["ari"] for k, _ in sets for m in ("leiden_res_1.0", "louvain", "phenograph", "hdbscan_15")]
    note = claim(all(v == 1.0 for v in flat), "Adjusted Rand index is 1.000 at every level.\n"
                 "Other methods also match the fine level,\nbut return only one level per run.")
    for q, line in enumerate(note.split("\n")):
        P.text(5.42, y0 + tall + 0.19 + 0.125 * q, line, color=SOFT)

    # F: nine labelled datasets
    y1 = 6.55
    data = [results(S, B, k) for k, _, _ in LABELLED]
    wins = sum(m["fissure"]["ari"] > m["leiden_res_1.0"]["ari"] for _, m in data)
    P.title(0.08, y1, "F", f"Clustering accuracy beats default Leiden on {wins} of {len(data)} labelled datasets")
    nrow = len(LABELLED) + 2
    blind = [i for i, r in enumerate(LABELLED) if r[2]]
    UP = 0.28                                         # FISSURE above the row's centre, other methods below it
    marks = {"louvain": ("o", GREY, 3.6), "phenograph": ("s", GREY, 3.4), "hdbscan_15": ("D", "white", 3.4)}
    for c, (met, lab) in enumerate((("ari", "Adjusted Rand index\n(clustering accuracy, 1 = perfect)"),
                                    ("nmi", "Normalized mutual information\n(shared with the labels, 1 = perfect)"),
                                    ("rare_f1", "F1 score of rare types\n(5 cells to 1% of cells, 1 = perfect)"))):
        ax = P.ax(1.47 + c * 2.03, y1 + 0.13, 1.88, 2.26)
        ax.axhspan(blind[0] - 0.5, blind[-1] + 0.45, color=BAND, lw=0, zorder=0)
        for i, (_, m) in enumerate(data):
            if met not in m["fissure"]:
                ax.text(0.5, i, "no rare classes", fontsize=6.8, color=SOFT, ha="center", va="center")
                continue
            sweep = [m[f"leiden_res_{r}"][met] for r in RESOLUTIONS]
            ax.plot([min(sweep), max(sweep)], [i] * 2, color=GOLD, lw=3, alpha=0.32, solid_capstyle="round", zorder=1)
            for name, (mk, face, ms) in marks.items():
                if name in m:
                    ax.plot(m[name][met], i + UP, mk, ms=ms, mfc=face, mec=GREY, mew=0.8, zorder=2, clip_on=False)
            ax.plot(m["leiden_res_1.0"][met], i, "o", ms=4.8, mfc=GOLD, mec="white", mew=0.5, zorder=3)
            ax.plot(m["fissure"][met], i - UP, "o", ms=5.6, mfc=NAVY, mec="white", mew=0.6, zorder=4)
        have = [m for _, m in data if met in m["fissure"]]
        i = nrow - 2
        ax.axhline(i - 0.55, color="#2A2A2A", lw=0.6)
        means = {name: np.mean([m[name][met] for m in have]) for name in ("fissure", "leiden_res_1.0", "louvain", "hdbscan_15")}
        for name in ("louvain", "hdbscan_15"):
            mk, face, ms = marks[name]
            ax.plot(means[name], i + UP, mk, ms=ms, mfc=face, mec=GREY, mew=0.8, zorder=2)
        ax.plot(means["leiden_res_1.0"], i, "o", ms=4.8, mfc=GOLD, mec="white", mew=0.5, zorder=3)
        ax.plot(means["fissure"], i - UP, "o", ms=5.6, mfc=NAVY, mec="white", mew=0.6, zorder=4)
        ax.annotate(fix(means["fissure"], 3), (means["fissure"], i - UP), xytext=(5, 0), textcoords="offset points",
                    fontsize=6.8, color=NAVY, fontweight="bold", va="center_baseline")
        ax.annotate(fix(means["leiden_res_1.0"], 3), (means["leiden_res_1.0"], i), xytext=(-5, -1), textcoords="offset points",
                    fontsize=6.8, color=GOLD_INK, va="center_baseline", ha="right")
        best = float(np.mean([max(m[f"leiden_res_{r}"][met] for r in RESOLUTIONS) for m in have]))
        ax.plot(best, i + 1, "o", ms=4.8, mfc="white", mec=GOLD, mew=1.2, zorder=3)
        ax.annotate(fix(best, 3), (best, i + 1), xytext=(5, 0), textcoords="offset points", fontsize=6.8, color=GOLD_INK, va="center_baseline")
        names = [f"{r[1]}, {short(d[0])}" for r, d in zip(LABELLED, data)] + ["Mean", "Leiden, best for each dataset"]
        rows_axis(ax, nrow, names if c == 0 else [""] * nrow)
        if c == 0:
            for tick in ax.get_yticklabels()[-2:]:
                tick.set_fontweight("bold")
        ax.set_xlim(-0.03, 1.03); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_xlabel(lab, labelpad=2, linespacing=1.2)
        claim(means["fissure"] > means["leiden_res_1.0"], f"{met}: the FISSURE mean label sits right of the Leiden one")
    noise = sorted(m["hdbscan_15"]["noise_frac"] for _, m in data)
    P.fig.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=6, mfc=NAVY, mec="white", label=f"FISSURE v{S['version'][:-2]} (no settings)"),
        Line2D([], [], marker="o", ls="", ms=5, mfc=GOLD, mec="white", label="Leiden, default resolution 1"),
        Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=GOLD, mew=1.2, label="Leiden, best resolution by the labels"),
        Line2D([], [], color=GOLD, lw=3, alpha=0.32, label="Leiden, resolution 0.2 to 5"),
        Line2D([], [], marker="o", ls="", ms=3.6, mfc=GREY, mec=GREY, label="Louvain"),
        Line2D([], [], marker="s", ls="", ms=3.4, mfc=GREY, mec=GREY, label="PhenoGraph (6 of 9 run)"),
        Line2D([], [], marker="D", ls="", ms=3.4, mfc="white", mec=GREY, mew=0.8,
               label=f"HDBSCAN ({100 * noise[0]:.0f}\u2013{100 * noise[-1]:.0f}% of points unassigned)"),
        Rectangle((0, 0), 1, 1, fc="#E6E8ED", ec="none", label="held out in v0.1.0")],
        loc="lower left", bbox_to_anchor=(0.03, 0.004), ncol=4, fontsize=6.8, handletextpad=0.5, columnspacing=1.6,
        labelspacing=0.45, handlelength=1.5, borderaxespad=0)
    claim(sum("phenograph" in m for _, m in data) == 6, "PhenoGraph was run on 6 of the 9 datasets")
    P.save(path)
    return P.fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs"), help="where the PNG file goes")
    ap.add_argument("--metrics", default=None, help="metrics of this release (JSON), checked against final_scorecard.json; "
                                                    "default: look beside this repository")
    ap.add_argument("--fonts", help="folder of extra .ttf files, for example Liberation Sans where Arial is missing")
    a = ap.parse_args()
    for name in sorted(os.listdir(a.fonts)) if a.fonts else ():
        if name.endswith(".ttf"):
            mpl.font_manager.fontManager.addfont(os.path.join(a.fonts, name))
    if not set(FACES) & set(mpl.font_manager.fontManager.get_font_names()):
        raise SystemExit("Labels are placed for Liberation Sans, Arial or Helvetica and none is installed; pass --fonts FOLDER")
    os.makedirs(a.out, exist_ok=True)
    return plate1(*load(a.metrics), os.path.join(a.out, "fig1_benchmark_overview.png"))


if __name__ == "__main__":
    main()
