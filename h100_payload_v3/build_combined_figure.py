"""Combined two-row headline figure (no doc-LENS).

Row 1: two Pareto scatters in the thesis_story_v4_agglens style —
       grade-delta vs D-SARI, grade-delta vs Agg-LENS (big star markers,
       Nemotron reference line, arrows from baseline).
Row 2: four paired box-plots vs baseline — Δgrade, ΔFKGL, ΔD-SARI, ΔAgg-LENS —
       arms +FPRT / +RR surg (ours) / +RR+FPRT / Nemotron.

All reference-based metrics vs Newsela v4. Writes
results/thesis_story_combined.png
"""
from __future__ import annotations

from pathlib import Path
import glob

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

RES = str(Path(__file__).resolve().parents[1] / "h100_payload_v3/results")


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
sl = pd.read_csv(f"{RES}/sari_lens_fixedv4.csv")
lg = pd.concat([pd.read_csv(f"{RES}/lgbm_grades.csv"), pd.read_csv(f"{RES}/nemotron_lgbm_grades.csv")])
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

ARMS_ALL = ["base", "surg", "surg_fprt", "base_fprt", "pre", "NEM"]
STYLE = {
    "base": dict(color="#7f7f7f", label="Llama-3B baseline (no gaze)", marker="o", ms=11),
    "base_fprt": dict(color="#c44e52", label="+ FPRT decoding (prior work)", marker="s", ms=10),
    "surg": dict(color="#1f6fd6", label="+ RR surgical rewriting (ours)", marker="*", ms=22),
    "surg_fprt": dict(color="#8ab6e8", label="+ RR surgical + FPRT", marker="D", ms=9),
    "pre": dict(color="#b0b0b0", label="pre-edit fidelity arm", marker="v", ms=10),
    "NEM": dict(color="#8c2d2d", label="Nemotron-Ultra 550B", marker="*", ms=20),
}


def wide(metric):
    s = M[metric]
    return s.unstack("arm")


# --- new Nemotron arms: paired draft -> surgical effect (for the extra box-plot bar) ---
import pandas as _pd
_suite = _pd.read_csv(f"{RES}/nem_rr_suite.csv")
_agnr = _pd.read_csv(f"{RES}/agglens_nemrr_v4.csv")
_agnr_w = _agnr.pivot(index="slug", columns="arm", values="agglens")
# Nemotron draft -> +RR-surgical, paired per article (its OWN baseline = nem_simple).
# grade columns added by the grade scorer; guard in case not yet present.
NEMRR_DIFF = {
    "FKGL": (_suite["fkgl_surg"] - _suite["fkgl_draft"]),
    "DSARI": (_suite["dsari_surg"] - _suite["dsari_draft"]),
    "AggLENS": (_agnr_w["nem_simple_rr"] - _agnr_w["nem_simple"]).dropna(),
}
if "grade_surg" in _suite.columns:
    NEMRR_DIFF["grade"] = (_suite["grade_surg"] - _suite["grade_draft"])
if "sari_surg" in _suite.columns:
    NEMRR_DIFF["SARI"] = (_suite["sari_surg"] - _suite["sari_draft"])
NEMRR_COLOR = "#d98c00"  # amber

fig = plt.figure(figsize=(15.5, 15))
gs = GridSpec(4, 2, height_ratios=[1.3, 1, 1, 1], hspace=0.45, wspace=0.24,
              left=0.07, right=0.80, top=0.91, bottom=0.05)

# ===================== ROW 1: two Pareto scatters =====================
def pareto(ax, ymetric, ylabel, title, legend=False):
    grade = wide("grade")
    ym = wide(ymetric)
    for a in ARMS_ALL:
        gx, gy = grade[a].dropna(), ym[a].dropna()
        xm, y0 = gx.mean(), gy.mean()
        xe = 1.96 * gx.std() / np.sqrt(len(gx))
        ye = 1.96 * gy.std() / np.sqrt(len(gy))
        st = STYLE[a]
        ax.errorbar(xm, y0, xerr=xe, yerr=ye, fmt=st["marker"], color=st["color"],
                    ms=st["ms"], mec="black", mew=0.8, capsize=3, lw=1.3, zorder=5)
    # Nemotron reference line + arrows from baseline to surg and base_fprt
    nem_x = wide("grade")["NEM"].mean()
    ax.axvline(nem_x, color="#7b1f1f", ls="--", lw=1.5, zorder=2)
    bx, by = grade["base"].mean(), ym["base"].mean()
    for a in ("surg", "base_fprt"):
        ax.annotate("", xy=(grade[a].mean(), ym[a].mean()), xytext=(bx, by),
                    arrowprops=dict(arrowstyle="-|>", color=STYLE[a]["color"], lw=1.6,
                                    shrinkA=12, shrinkB=12, alpha=0.85))
    ax.set_xlim(-0.4, -9.4)
    ax.set_xlabel("Reading-grade change vs. source (LGBM)   → simpler", fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3, ls=":")
    ax.text(nem_x + 0.15, ax.get_ylim()[0] + 0.06 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
            "Nemotron level", color="#7b1f1f", fontsize=8.5, rotation=90, va="bottom")


axA1 = fig.add_subplot(gs[0, 0])
axA2 = fig.add_subplot(gs[0, 1])
pareto(axA1, "DSARI", "D-SARI (vs v4)   → better edit match",
       "A.  Simplification vs. D-SARI  (human edit-op match)")
pareto(axA2, "AggLENS", "Agg-LENS (vs v4)   → closer to human",
       "B.  Simplification vs. Agg-LENS  (semantic closeness)")

# shared legend on the right side of the whole figure (outside the panels)
handles = [plt.Line2D([], [], color=s["color"], marker=s["marker"], ls="",
                      ms=min(s["ms"], 12), mec="black", mew=0.6) for s in STYLE.values()]
fig.legend(handles, [s["label"] for s in STYLE.values()],
           loc="center left", bbox_to_anchor=(0.835, 0.74), fontsize=9.5,
           framealpha=0.95, title="Arms", title_fontsize=10)

# ============ ROWS 2-3: four paired box-plots (2 per row) ============
# Llama arms compared vs Llama baseline; extra amber bar = Nemotron+RR vs its OWN draft.
BOX_ARMS = ["base_fprt", "surg", "surg_fprt", "NEM"]
BOX_TICK = ["+FPRT\n(prior)", "+RR surg.\n(ours)", "+RR+FPRT", "Nemotron\n550B"]
BOX_COLOR = {a: STYLE[a]["color"] for a in BOX_ARMS}
PANELS = [  # (metric, lower_better, title, ylab)  -> placed C,D / E,F
    ("grade", True, "C.  Δ grade vs. baseline", "Δ grade change"),
    ("FKGL", True, "D.  Δ FKGL vs. baseline", "Δ FKGL grade"),
    ("DSARI", False, "E.  Δ D-SARI vs. baseline", "Δ D-SARI"),
    ("AggLENS", False, "F.  Δ Agg-LENS vs. baseline", "Δ Agg-LENS"),
]


def box_panel(ax, metric, lower_better, title, ylab):
    diffs = [(wide(metric)[a] - wide(metric)["base"]).dropna() for a in BOX_ARMS]
    labels = list(BOX_TICK)
    colors = [BOX_COLOR[a] for a in BOX_ARMS]
    bp = ax.boxplot(diffs, patch_artist=True, widths=0.6, showmeans=True,
                    meanprops=dict(marker="D", mfc="white", mec="black", ms=4.5),
                    medianprops=dict(color="black", lw=1.3), showfliers=False)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.75)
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
    ax.set_xticks(range(1, len(diffs) + 1), labels, fontsize=7.5)
    arrow = "↓ better (simpler)" if lower_better else "↑ better"
    ax.set_ylabel(f"{ylab}   {arrow}", fontsize=9.5)
    ax.set_title(title, fontsize=10.5)
    ax.grid(axis="y", alpha=0.3, ls=":")


# rows 2-3: the Llama experiment (arms vs Llama-3B baseline)
positions = [(1, 0), (1, 1), (2, 0), (2, 1)]
for (metric, lb, title, ylab), (r, c) in zip(PANELS, positions):
    box_panel(fig.add_subplot(gs[r, c]), metric, lb, title, ylab)

# ---- ROW 4: the Nemotron experiment (nem_simple -> +RR), its OWN baseline ----
# one panel spanning both columns, with up to 5 paired metrics side by side.
NEM_METRICS = [("grade", True, "grade"), ("FKGL", True, "FKGL"),
               ("DSARI", False, "D-SARI"), ("SARI", False, "SARI"),
               ("AggLENS", False, "Agg-LENS")]
axN = fig.add_subplot(gs[3, :])
present = [(m, lo, lab) for m, lo, lab in NEM_METRICS if m in NEMRR_DIFF]
# z-score each metric's diffs so they share one axis (different units)
import numpy as _np
zdiffs, ticks, sigtxt = [], [], []
for m, lo, lab in present:
    d = NEMRR_DIFF[m].dropna()
    wins = (d < 0).sum() if lo else (d > 0).sum()
    p = stats.wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0
    stars = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "n.s."
    sd = d.std() or 1.0
    zdiffs.append((d / sd))   # scale to SD units so panels are comparable
    arrow = "↓" if lo else "↑"
    ticks.append(f"{lab}{arrow}\nΔ={d.mean():+.2f}")
    sigtxt.append((wins, len(d), stars, wins/len(d) > 0.5))
bp = axN.boxplot(zdiffs, patch_artist=True, widths=0.55, showmeans=True,
                 meanprops=dict(marker="D", mfc="white", mec="black", ms=4.5),
                 medianprops=dict(color="black", lw=1.3), showfliers=False)
for patch in bp["boxes"]:
    patch.set_facecolor(NEMRR_COLOR); patch.set_alpha(0.8)
axN.axhline(0, color="black", lw=1)
ymax = max(d.quantile(0.95) for d in zdiffs); span = ymax - min(d.quantile(0.05) for d in zdiffs)
for i, (wins, n, stars, good) in enumerate(sigtxt, 1):
    axN.text(i, ymax + 0.10 * span, f"{wins}/{n}\n{stars}", ha="center",
             fontsize=8, fontweight="bold", color="#1a7a1a" if good else "#a33333")
axN.set_xticks(range(1, len(present) + 1), ticks, fontsize=8.5)
axN.set_ylabel("Δ vs draft  (SD units)", fontsize=9.5)
axN.set_title("G.  Nemotron experiment — paired effect of RR-surgical on the SIMPLE Nemotron draft "
              "(baseline = Nemotron-simple, NOT Llama). Near-zero everywhere: no headroom on a strong draft.",
              fontsize=10.5)
axN.grid(axis="y", alpha=0.3, ls=":")

# legend (Llama arms only; the Nemotron row is self-labeled)
fig.legends.clear()
fig.legend(handles, [s["label"] for s in STYLE.values()],
           loc="center left", bbox_to_anchor=(0.805, 0.74), fontsize=9,
           framealpha=0.95, title="Llama arms (rows A-F)", title_fontsize=9.5)

fig.suptitle("RR-surgical helps a WEAK draft, not a STRONG one. On Llama-3B (A-F) it is the only arm beating the\n"
             "baseline on simplification (grade, FKGL) and edit-match (D-SARI). On Nemotron's already-simple draft (G)\n"
             "it adds no simplification and slightly hurts quality — its value scales with available headroom.",
             fontsize=12, fontweight="bold", y=0.978)

out = f"{RES}/thesis_story_combined.png"
fig.savefig(out, dpi=200)
fig.savefig(out.replace(".png", ".pdf"))
print("wrote", out)


if __name__ == "__main__":
    pass
