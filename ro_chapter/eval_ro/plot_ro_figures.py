"""RO chapter figures, mirroring the EN diagrams (plot_boxes.py / build_scorecard.py).

Reads outputs/ro_scorecard_perslug.csv. Writes to outputs/:
  ro_grade_dsari_scatter.{pdf,png}   per-arm grade-Δ × D-SARI Pareto (EN's left panel)
  ro_boxplots.{pdf,png}              EN-style box grid: Δgrade, FKGL-RO, D-SARI, BERT_src
Agg-LENS is omitted (English-only metric, no calibrated RO port).
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
df = pd.read_csv(OUT / "ro_scorecard_perslug.csv")

# --- append Nemotron-Newsela (RO) per-slug rows as a frontier-ceiling bar ---
# mirrors the English box figure, which shows Nemotron 550B alongside the
# Llama variants. Metrics come from nemotron_ro_v4.csv (+ grade from
# lgbm_grades_nem_ro.csv); they are stored under arm == "NEM".
try:
    _nv4 = pd.read_csv(OUT / "nemotron_ro_v4.csv")
    _nv4 = _nv4[_nv4["arm"] == "NEM_newsela"].copy()
    _ng = pd.read_csv(OUT / "lgbm_grades_nem_ro.csv")
    _ng = _ng[_ng["arm"] == "Nnewsela"][["slug", "grade_delta"]]
    _nem = _nv4.merge(_ng, on="slug", how="inner")
    _nem["arm"] = "NEM"
    # align column names to ro_scorecard_perslug (bertscore_f1, dsari, etc.)
    keep = [c for c in df.columns if c in _nem.columns]
    df = pd.concat([df, _nem[keep]], ignore_index=True)
except FileNotFoundError:
    pass

ARM_ORDER = ["A", "B", "C", "D", "E"]
ARM_LABEL = {
    "A": "A baseline",
    "B": "B FPRT ungated",
    "C": "C RR-surgical (ours)",
    "D": "D surgical+FPRT",
    "E": "E pre-surgical+FPRT",
    "NEM": "Nemotron\n550B (ceiling)",
}
# EN-matched box-plot colours (from build_box_figures.py): B red, C blue (ours),
# D light blue, E grey, NEM dark red (frontier ceiling). OURS_RED = C edge.
OURS_RED = "#d11507"
BOX_COLOR = {"B": "#c44e52", "C": "#1f6fd6", "D": "#8ab6e8",
             "E": "#b0b0b0", "NEM": "#8c2d2d"}
BOX_TICK = {"B": "B\nFPRT\nungated", "C": "C\n+RR surg.\n(ours)",
            "D": "D\n+RR+FPRT", "E": "E\npre-surgical",
            "NEM": "Nemotron\n550B (ceiling)"}

# colour the proposed arm (C) distinctly; FPRT arms in a warm family.
ARM_COLOR = {"A": "#6c757d", "B": "#e8833a", "C": "#1f4e8c",
             "D": "#c0392b", "E": "#d4a017"}

# ---- EN-matched Pareto style (from build_scorecard.py STYLE/pareto) ----
# (colour, marker, markersize) mirroring the English headline figure, with the
# RO variants mapped onto the same visual roles and the 3 Nemotron arms added.
EN_STYLE = {
    "A": ("#7f7f7f", "o", 11),   # baseline    (EN 'base')
    "C": ("#1f6fd6", "*", 22),   # surgical    (EN 'surg', ours)
    "D": ("#8ab6e8", "D", 9),    # surg+FPRT   (EN 'surg_fprt')
    "B": ("#c44e52", "s", 10),   # base+FPRT   (EN 'base_fprt')
    "E": ("#b0b0b0", "v", 10),   # presurgical (EN 'pre')
    "Nsimple":   ("#d98c2b", "P", 13),   # Nemotron simple draft
    "Nsimplerr": ("#b5651d", "X", 13),   # Nemotron simple + RR
    "Nnewsela":  ("#8c2d2d", "*", 20),   # Nemotron ceiling (EN 'NEM')
}
EN_LABEL = {
    "A": "A  Llama-3B baseline", "B": "B  FPRT ungated",
    "C": "C  RR-surgical (ours)", "D": "D  RR-surg + FPRT",
    "E": "E  pre-surgical + FPRT",
    "Nsimple": "Nemotron-simple (draft)",
    "Nsimplerr": "Nemotron-simple + RR",
    "Nnewsela": "Nemotron 3 Ultra (Newsela)",
}


def _load_nem():
    """Per-slug Nemotron grade Δ + D-SARI on the same v4 basis as the Llama arms."""
    g = pd.read_csv(OUT / "lgbm_grades_nem_ro.csv")      # arm in {Nsimple,Nsimplerr,Nnewsela}
    v4 = pd.read_csv(OUT / "nemotron_ro_v4.csv")          # arm in {NEM_simple,...}
    nem_map = {"NEM_simple": "Nsimple", "NEM_simple_rr": "Nsimplerr",
               "NEM_newsela": "Nnewsela"}
    v4 = v4.assign(arm=v4["arm"].map(nem_map))
    m = v4[["arm", "slug", "dsari"]].merge(
        g[["arm", "slug", "grade_delta"]], on=["arm", "slug"], how="inner")
    return m


def scatter_grade_dsari():
    nem = _load_nem()
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.86, bottom=0.12)

    # letter annotations for the five Llama variants (A-E)
    LETTER = {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E"}

    def plot_point(sub, key):
        gx, gy = sub["grade_delta"], sub["dsari"]
        xm, ym = gx.mean(), gy.mean()
        xe = 1.96 * gx.std() / np.sqrt(len(gx))
        ye = 1.96 * gy.std() / np.sqrt(len(gy))
        c, mk, ms = EN_STYLE[key]
        # highlight the proposed method (C) with a bold red ring behind the marker
        if key == "C":
            ax.plot(xm, ym, "o", ms=ms + 14, mfc="none", mec="#d11507",
                    mew=2.6, zorder=4)
        ax.errorbar(xm, ym, xerr=xe, yerr=ye, fmt=mk, color=c, ms=ms,
                    mec="black", mew=0.8, capsize=3, lw=1.3, zorder=5,
                    label=EN_LABEL[key])
        # A-E letter label next to each Llama variant
        if key in LETTER:
            ax.annotate(LETTER[key], (xm, ym), textcoords="offset points",
                        xytext=(10, 9), fontsize=11, fontweight="bold",
                        color=("#d11507" if key == "C" else "#333333"), zorder=6)

    for a in ARM_ORDER:
        plot_point(df[df["arm"] == a], a)
    for key in ["Nsimple", "Nsimplerr", "Nnewsela"]:
        plot_point(nem[nem["arm"] == key], key)

    ax.set_xlim(-0.4, -9.6)  # inverted: simpler (more negative) to the right (EN convention)
    ax.set_xlabel("Reading-grade change vs. source (LightGBM)   $\\rightarrow$ simpler",
                  fontsize=11)
    ax.set_ylabel("D-SARI (vs v4)   $\\rightarrow$ better edit match", fontsize=11)
    ax.grid(alpha=0.3, ls=":")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
    # No in-figure title: the LaTeX caption is the single description.
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"ro_grade_dsari_scatter.{ext}", dpi=200)
    plt.close(fig)
    print("wrote ro_grade_dsari_scatter.{pdf,png}")


def box(ax, col, title, ylabel, lower_better=False, ylim=None):
    """Paired deltas vs. baseline A, per slug (EN style): solid line at 0,
    win-count + Wilcoxon stars above each box. Variants B-E only (A is ref).
    ylim clips the y-axis (used for FKGL-RO, where a few FPRT-collapse outputs
    produce extreme deltas that otherwise flatten the visible distribution)."""
    import numpy as np
    from scipy import stats
    wide = df.pivot_table(index="slug", columns="arm", values=col)
    # B, C, D, E, NEM paired against baseline A (same order/colours as the
    # English box figure). NEM is the frontier-ceiling reference bar.
    delta_arms = ["B", "C", "D", "E", "NEM"]
    diffs = [(wide[a] - wide["A"]).dropna() for a in delta_arms]
    bp = ax.boxplot(diffs, showmeans=True, meanline=True, patch_artist=True,
                    widths=0.6, showfliers=False)
    for i, patch in enumerate(bp["boxes"]):
        a = delta_arms[i]
        patch.set_facecolor(BOX_COLOR[a]); patch.set_alpha(0.78)
        if a == "C":   # highlight the proposed method
            patch.set_edgecolor(OURS_RED); patch.set_linewidth(2.4)
        else:
            patch.set_edgecolor("black"); patch.set_linewidth(0.8)
    for med in bp["medians"]:
        med.set_color("black"); med.set_linewidth(1.3)
    for m in bp["means"]:
        m.set_color("#333333"); m.set_linestyle("--")
    ax.axhline(0, color="black", lw=1)   # baseline (A) reference line
    if ylim is not None:
        ymin, ymax = ylim
    else:
        ymax = max(d.quantile(0.98) for d in diffs)
        ymin = min(d.quantile(0.02) for d in diffs)
    span = (ymax - ymin) or 1.0
    for i, d in enumerate(diffs, 1):
        wins = (d < 0).sum() if lower_better else (d > 0).sum()
        p = stats.wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0
        stars = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "n.s."
        good = wins / len(d) > 0.5
        ax.text(i, ymax + 0.12 * span, f"{wins}/{len(d)}\n{stars}", ha="center",
                fontsize=7.5, fontweight="bold", color="#1a7a1a" if good else "#a33333")
    ax.set_ylim(ymin - 0.12 * span, ymax + 0.42 * span)
    arrow = " $\\downarrow$ better" if lower_better else " $\\uparrow$ better"
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel + arrow, fontsize=9.5)
    ax.set_xticks(range(1, len(delta_arms) + 1),
                  [BOX_TICK[a] for a in delta_arms], fontsize=7.5)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    for i, a in enumerate(delta_arms):
        if a == "C":   # proposed method label in bold red
            ax.get_xticklabels()[i].set_color(OURS_RED)
            ax.get_xticklabels()[i].set_fontweight("bold")


def boxplots():
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    box(axes[0][0], "grade_delta", "Δ grade vs. baseline", "Δ grade level", lower_better=True)
    # FKGL-RO clipped: a few FPRT-collapse outputs push deltas above +300,
    # which otherwise flattens every box. The clip keeps the bulk legible;
    # the collapse outputs are hidden (showfliers=False) and reported elsewhere.
    box(axes[0][1], "fkgl_ro", "Δ FKGL-RO vs. baseline", "Δ FKGL-RO",
        lower_better=True, ylim=(-14, 8))
    box(axes[1][0], "dsari", "Δ D-SARI vs. baseline", "Δ D-SARI")
    box(axes[1][1], "bertscore_f1", "Δ BERTScore vs. baseline", "Δ BERTScore F1")
    # No in-figure suptitle: the LaTeX caption is the single description.
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"ro_boxplots.{ext}", dpi=200)
    plt.close(fig)
    print("wrote ro_boxplots.{pdf,png}")


def nemotron_boxplots():
    """RO Nemotron headroom: paired effect of RR-surgical on the simple Nemotron
    draft (baseline = Nemotron-simple). Mirrors the EN nemotron box figure."""
    import numpy as np
    v4 = pd.read_csv(OUT / "nemotron_ro_v4.csv")
    g = pd.read_csv(OUT / "lgbm_grades_nem_ro.csv")
    # pivot simple vs simple+RR per slug
    def diff(df, col, a_draft, a_surg, arm_col="arm"):
        w = df.pivot_table(index="slug", columns=arm_col, values=col)
        if a_draft in w and a_surg in w:
            return (w[a_surg] - w[a_draft]).dropna()
        return pd.Series(dtype=float)
    metrics = [
        ("grade", diff(g, "grade_delta", "Nsimple", "Nsimplerr"), True, "grade"),
        ("fkgl_ro", diff(v4, "fkgl_ro", "NEM_simple", "NEM_simple_rr"), True, "FKGL-RO"),
        ("dsari", diff(v4, "dsari", "NEM_simple", "NEM_simple_rr"), False, "D-SARI"),
        ("sari", diff(v4, "sari", "NEM_simple", "NEM_simple_rr"), False, "SARI"),
        ("bert", diff(v4, "bertscore_f1", "NEM_simple", "NEM_simple_rr"), False, "BERTScore"),
    ]
    metrics = [(k, d, lo, lab) for k, d, lo, lab in metrics if len(d) > 0]
    from scipy import stats as _st
    fig, ax = plt.subplots(figsize=(11, 5.0))
    zdiffs, ticks, sigtxt = [], [], []
    for k, d, lo, lab in metrics:
        sd = d.std() or 1.0
        zdiffs.append(d / sd)
        wins = (d < 0).sum() if lo else (d > 0).sum()
        p = _st.wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0
        stars = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "n.s."
        arrow = "$\\downarrow$" if lo else "$\\uparrow$"
        ticks.append(f"{lab}{arrow}\nΔ={d.mean():+.2f}")
        sigtxt.append((wins, len(d), stars, wins / len(d) > 0.5))
    bp = ax.boxplot(zdiffs, patch_artist=True, widths=0.55, showmeans=True,
                    meanprops=dict(marker="D", mfc="white", mec="black", ms=4.5),
                    medianprops=dict(color="black", lw=1.3), showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#d98c00"); patch.set_alpha(0.8)
    ax.axhline(0, color="black", lw=1)
    ymax = max(d.quantile(0.95) for d in zdiffs)
    span = ymax - min(d.quantile(0.05) for d in zdiffs)
    for i, (wins, n, stars, good) in enumerate(sigtxt, 1):
        ax.text(i, ymax + 0.10 * span, f"{wins}/{n}\n{stars}", ha="center",
                fontsize=8, fontweight="bold", color="#1a7a1a" if good else "#a33333")
    ax.set_xticks(range(1, len(metrics) + 1), ticks, fontsize=9)
    ax.set_ylabel("Δ vs draft  (SD units)", fontsize=10)
    # No in-figure title: the LaTeX caption is the single description.
    ax.grid(axis="y", linestyle=":", alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"ro_nemotron_boxes.{ext}", dpi=200)
    plt.close(fig)
    print("wrote ro_nemotron_boxes.{pdf,png}")


if __name__ == "__main__":
    scatter_grade_dsari()
    boxplots()
    nemotron_boxplots()
