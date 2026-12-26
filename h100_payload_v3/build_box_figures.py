"""Split box-plot figures for the EN results chapter (companion to the
standalone Pareto `thesis_story_pareto2.pdf`).

Writes two separate figures:
  results/thesis_story_llama_boxes.{pdf,png}
      4 paired box-plots (grade, FKGL, D-SARI, Agg-LENS) for the Llama A-E
      experiment vs the Llama-3B baseline, with Nemotron-Ultra shown as a
      reference bar (validity of the approach against the frontier ceiling).
      The proposed arm (+RR surgical, ours) is highlighted in red.
  results/thesis_story_nemotron_boxes.{pdf,png}
      The Nemotron headroom experiment: paired effect of RR-surgical on the
      already-simple Nemotron draft (baseline = Nemotron-simple, NOT Llama).

All reference-based metrics vs Newsela v4. Reads the same CSVs as
build_combined_figure.py.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

RES = str(Path(__file__).resolve().parents[1] / "h100_payload_v3/results")
OURS_RED = "#d11507"


def arm_of(c):
    c = str(c)
    if "nemotron" in c.lower():
        return "NEM"
    if c.startswith("pre/") or "presurgical" in c:
        return "pre"
    if "gate1_surg" in c:
        return "surg_fprt"
    if "gate0_surg" in c:
        return "surg"
    if "wfm2" in c:
        return "base_fprt"
    return "base"


# ---- load metrics (per arm,slug) ----
ag = pd.read_csv(f"{RES}/agglens_fixedv4.csv")
ds = pd.read_csv(f"{RES}/dsari_fixedv4.csv")
lg = pd.concat([pd.read_csv(f"{RES}/lgbm_grades.csv"),
                pd.read_csv(f"{RES}/nemotron_lgbm_grades.csv")])
lg = lg[~lg.filename.str.endswith("_clean.jsonl")]
lg["arm"] = lg.config.map(arm_of)
fk = pd.read_csv(f"{RES}/fkgl.csv")
fk = fk[fk.arm != "v0_source"]

M = {
    "grade": lg.set_index(["arm", "slug"])["grade_delta"],
    "FKGL": fk.set_index(["arm", "slug"])["fkgl"],
    "DSARI": ds.set_index(["arm", "slug"])["dsari"],
    "AggLENS": ag.set_index(["arm", "slug"])["agglens"],
}


def wide(metric):
    return M[metric].unstack("arm")


# ============================================================
# Figure 1: Llama A-E box plots (vs Llama baseline) + Nemotron reference bar
# ============================================================
# new lettering: B = FPRT ungated, C = RR-surgical (ours), D = surgical+FPRT,
# E = pre-surgical. NEM is the frontier ceiling reference.
BOX_ARMS = ["base_fprt", "surg", "surg_fprt", "pre", "NEM"]
BOX_TICK = ["B\n+FPRT\n(prior)", "C\n+RR surg.\n(ours)", "D\n+RR+FPRT",
            "E\npre-surgical", "Nemotron\n550B (ceiling)"]
BOX_COLOR = {"base_fprt": "#c44e52", "surg": "#1f6fd6", "surg_fprt": "#8ab6e8",
             "pre": "#b0b0b0", "NEM": "#8c2d2d"}

PANELS = [
    ("grade", True, "Δ grade vs. baseline", "Δ grade change"),
    ("FKGL", True, "Δ FKGL vs. baseline", "Δ FKGL grade"),
    ("DSARI", False, "Δ D-SARI vs. baseline", "Δ D-SARI"),
    ("AggLENS", False, "Δ Agg-LENS vs. baseline", "Δ Agg-LENS"),
]


def box_panel(ax, metric, lower_better, title, ylab):
    diffs = [(wide(metric)[a] - wide(metric)["base"]).dropna() for a in BOX_ARMS]
    bp = ax.boxplot(diffs, patch_artist=True, widths=0.6, showmeans=True,
                    meanprops=dict(marker="D", mfc="white", mec="black", ms=4.5),
                    medianprops=dict(color="black", lw=1.3), showfliers=False)
    for i, (patch, a) in enumerate(zip(bp["boxes"], BOX_ARMS)):
        patch.set_facecolor(BOX_COLOR[a]); patch.set_alpha(0.78)
        if a == "surg":  # highlight the proposed method
            patch.set_edgecolor(OURS_RED); patch.set_linewidth(2.4)
    ax.axhline(0, color="black", lw=1)
    ymax = max(d.quantile(0.98) for d in diffs)
    ymin = min(d.quantile(0.02) for d in diffs)
    span = ymax - ymin or 1.0
    for i, d in enumerate(diffs, 1):
        wins = (d < 0).sum() if lower_better else (d > 0).sum()
        p = stats.wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0
        stars = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "n.s."
        good = wins / len(d) > 0.5
        ax.text(i, ymax + 0.12 * span, f"{wins}/{len(d)}\n{stars}", ha="center",
                fontsize=7.5, fontweight="bold", color="#1a7a1a" if good else "#a33333")
    ax.set_ylim(ymin - 0.12 * span, ymax + 0.44 * span)
    ax.set_xticks(range(1, len(diffs) + 1), BOX_TICK, fontsize=7.5)
    # bold-red the OURS tick label
    for i, a in enumerate(BOX_ARMS):
        if a == "surg":
            ax.get_xticklabels()[i].set_color(OURS_RED)
            ax.get_xticklabels()[i].set_fontweight("bold")
    arrow = "↓ better (simpler)" if lower_better else "↑ better"
    ax.set_ylabel(f"{ylab}   {arrow}", fontsize=9.5)
    ax.set_title(title, fontsize=10.5)
    ax.grid(axis="y", alpha=0.3, ls=":")


figL, axesL = plt.subplots(2, 2, figsize=(13, 9))
for (metric, lb, title, ylab), ax in zip(PANELS, axesL.ravel()):
    box_panel(ax, metric, lb, title, ylab)
# No in-figure suptitle: the LaTeX caption is the single description.
figL.tight_layout()
for ext in ("pdf", "png"):
    figL.savefig(f"{RES}/thesis_story_llama_boxes.{ext}", dpi=200)
plt.close(figL)
print("wrote thesis_story_llama_boxes.{pdf,png}")


# ============================================================
# Figure 2: Nemotron headroom box plots (paired +RR vs its OWN draft)
# ============================================================
_suite = pd.read_csv(f"{RES}/nem_rr_suite.csv")
_agnr = pd.read_csv(f"{RES}/agglens_nemrr_v4.csv")
_agnr_w = _agnr.pivot(index="slug", columns="arm", values="agglens")
NEMRR_DIFF = {
    "FKGL": (_suite["fkgl_surg"] - _suite["fkgl_draft"]),
    "DSARI": (_suite["dsari_surg"] - _suite["dsari_draft"]),
    "AggLENS": (_agnr_w["nem_simple_rr"] - _agnr_w["nem_simple"]).dropna(),
}
if "grade_surg" in _suite.columns:
    NEMRR_DIFF["grade"] = (_suite["grade_surg"] - _suite["grade_draft"])
if "sari_surg" in _suite.columns:
    NEMRR_DIFF["SARI"] = (_suite["sari_surg"] - _suite["sari_draft"])
NEMRR_COLOR = "#d98c00"

NEM_METRICS = [("grade", True, "grade"), ("FKGL", True, "FKGL"),
               ("DSARI", False, "D-SARI"), ("SARI", False, "SARI"),
               ("AggLENS", False, "Agg-LENS")]
present = [(m, lo, lab) for m, lo, lab in NEM_METRICS if m in NEMRR_DIFF]

figN, axN = plt.subplots(figsize=(11, 5.2))
zdiffs, ticks, sigtxt = [], [], []
for m, lo, lab in present:
    d = NEMRR_DIFF[m].dropna()
    wins = (d < 0).sum() if lo else (d > 0).sum()
    p = stats.wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0
    stars = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "n.s."
    sd = d.std() or 1.0
    zdiffs.append(d / sd)
    arrow = "↓" if lo else "↑"
    ticks.append(f"{lab}{arrow}\nΔ={d.mean():+.2f}")
    sigtxt.append((wins, len(d), stars, wins / len(d) > 0.5))
bp = axN.boxplot(zdiffs, patch_artist=True, widths=0.55, showmeans=True,
                 meanprops=dict(marker="D", mfc="white", mec="black", ms=4.5),
                 medianprops=dict(color="black", lw=1.3), showfliers=False)
for patch in bp["boxes"]:
    patch.set_facecolor(NEMRR_COLOR); patch.set_alpha(0.8)
axN.axhline(0, color="black", lw=1)
ymax = max(d.quantile(0.95) for d in zdiffs)
span = ymax - min(d.quantile(0.05) for d in zdiffs)
for i, (wins, n, stars, good) in enumerate(sigtxt, 1):
    axN.text(i, ymax + 0.10 * span, f"{wins}/{n}\n{stars}", ha="center",
             fontsize=8, fontweight="bold", color="#1a7a1a" if good else "#a33333")
axN.set_xticks(range(1, len(present) + 1), ticks, fontsize=9)
axN.set_ylabel("Δ vs draft  (SD units)", fontsize=10)
# No in-figure title: the LaTeX caption is the single description.
axN.grid(axis="y", alpha=0.3, ls=":")
figN.tight_layout()
for ext in ("pdf", "png"):
    figN.savefig(f"{RES}/thesis_story_nemotron_boxes.{ext}", dpi=200)
plt.close(figN)
print("wrote thesis_story_nemotron_boxes.{pdf,png}")
