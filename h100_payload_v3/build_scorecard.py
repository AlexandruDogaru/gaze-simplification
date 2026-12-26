"""Full per-arm scorecard + headline figure, all metrics vs Newsela v4.

Drops document-level LENS entirely (proven invalid by truncation; the
sentence-aggregated and Agg-LENS analyses replace it). Metrics kept:
  grade_delta (LGBM, ref-free, lower=simpler)
  FKGL        (ref-free readability, lower=simpler)
  D-SARI      (doc-level SARI vs v4, higher=better edit match)
  AggLENS     (Maddela&Alva-Manchego 2025 vs v4, higher=closer to human)
  SARI        (vs v4, higher=better)
  BERTScore   (vs v0 source, higher=more meaning preserved)

Outputs:
  results/scorecard_means.csv        per-arm means
  results/scorecard_paired.csv       paired Δ vs base + p-values
  results/scorecard_table.png        rendered table
  results/thesis_story_pareto2.png   two side-by-side Pareto panels
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

RES = (Path(__file__).resolve().parents[1] / "h100_payload_v3/results")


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


def load_metrics() -> dict[str, pd.Series]:
    M = {}
    ag = pd.read_csv(RES / "agglens_fixedv4.csv")
    M["AggLENS"] = ag.set_index(["arm", "slug"])["agglens"]
    ds = pd.read_csv(RES / "dsari_fixedv4.csv")
    M["DSARI"] = ds.set_index(["arm", "slug"])["dsari"]
    sl = pd.read_csv(RES / "sari_lens_fixedv4.csv")
    M["SARI"] = sl.set_index(["arm", "slug"])["sari_v4"]
    M["LENSdoc"] = sl.set_index(["arm", "slug"])["lens_v4"]  # whole-article LENS (truncates)
    ls = pd.read_csv(RES / "lens_sentence_aligned_v4.csv")
    ls["arm"] = ls.config.map(arm_of)
    M["LENS"] = ls.set_index(["arm", "slug"])["lens_sent_mean"]
    lg = pd.concat([pd.read_csv(RES / "lgbm_grades.csv"),
                    pd.read_csv(RES / "nemotron_lgbm_grades.csv")])
    lg = lg[~lg.filename.str.endswith("_clean.jsonl")]
    lg["arm"] = lg.config.map(arm_of)
    M["gradeDelta"] = lg.set_index(["arm", "slug"])["grade_delta"]
    bs = pd.read_csv(RES / "bertscore_vs_source.csv")
    bs["arm"] = bs.config.map(arm_of)
    M["BERTsrc"] = bs.set_index(["arm", "slug"])["bertscore_src_F1"]
    fk = pd.read_csv(RES / "fkgl.csv")
    fk = fk[fk.arm != "v0_source"]
    M["FKGL"] = fk.set_index(["arm", "slug"])["fkgl"]

    # --- 2 new Nemotron arms (simple prompt) from nem_rr_suite.csv ---
    # draft columns -> nem_simple ; surg columns -> nem_simple_rr
    suite_p = RES / "nem_rr_suite.csv"
    if suite_p.exists():
        su = pd.read_csv(suite_p)
        for arm, sfx in (("nem_simple", "draft"), ("nem_simple_rr", "surg")):
            idx = pd.MultiIndex.from_arrays([[arm] * len(su), su.slug], names=["arm", "slug"])
            M["FKGL"] = pd.concat([M["FKGL"], pd.Series(su[f"fkgl_{sfx}"].values, index=idx)])
            M["DSARI"] = pd.concat([M["DSARI"], pd.Series(su[f"dsari_{sfx}"].values, index=idx)])
            M["BERTsrc"] = pd.concat([M["BERTsrc"], pd.Series(su[f"bert_{sfx}"].values, index=idx)])
            if f"sari_{sfx}" in su.columns:
                M["SARI"] = pd.concat([M["SARI"], pd.Series(su[f"sari_{sfx}"].values, index=idx)])
            # NOTE: grade for the new arms is ABSOLUTE output grade, not the
            # delta-vs-source the gradeDelta column holds for the other arms,
            # so it is NOT added here (would mix two quantities). The Nemotron
            # figure row uses grade *change* (surg-draft), a proper paired delta.
    # Agg-LENS for the new arms, if scored
    ag_nr = RES / "agglens_nemrr_v4.csv"
    if ag_nr.exists():
        an = pd.read_csv(ag_nr)
        M["AggLENS"] = pd.concat([M["AggLENS"], an.set_index(["arm", "slug"])["agglens"]])
    return M


ARMS = ["base", "surg", "surg_fprt", "base_fprt", "pre", "NEM",
        "nem_simple", "nem_simple_rr"]
LABELS = {"base": "A  Llama-3B baseline", "surg": "C  RR-surgical (ours)",
          "surg_fprt": "D  RR-surg + FPRT", "base_fprt": "B  FPRT ungated",
          "pre": "E  pre-surgical + FPRT", "NEM": "Nemotron-Ultra 550B",
          "nem_simple": "Nemotron-simple (draft)", "nem_simple_rr": "Nemotron-simple + RR"}
# metric columns in display order; lower_better marked
COLS = ["gradeDelta", "FKGL", "DSARI", "AggLENS", "SARI", "LENS", "LENSdoc", "BERTsrc"]
LOWER_BETTER = {"gradeDelta", "FKGL"}
PRETTY = {"gradeDelta": "grade Δ↓", "FKGL": "FKGL↓", "DSARI": "D-SARI↑",
          "AggLENS": "Agg-LENS↑", "SARI": "SARI↑", "LENS": "LENS-sent↑",
          "LENSdoc": "LENS-doc↑", "BERTsrc": "BERTScore↑"}


def main() -> None:
    M = load_metrics()

    # ---- means table ----
    means = pd.DataFrame(index=ARMS, columns=COLS, dtype=float)
    for a in ARMS:
        for k in COLS:
            s = M[k]
            means.loc[a, k] = (s.xs(a, level="arm").mean()
                               if a in s.index.get_level_values("arm") else np.nan)
    means.to_csv(RES / "scorecard_means.csv")

    # ---- paired vs reference arm ----
    # most arms compare to the Llama baseline; the two Nemotron-simple arms
    # compare to their own draft (nem_simple) so the Δ isolates RR-surgical.
    REF_OF = {"nem_simple_rr": "nem_simple"}
    rows = []
    for a in ARMS:
        if a in ("base", "nem_simple"):
            continue
        ref = REF_OF.get(a, "base")
        for k in COLS:
            s = M[k]
            if a not in s.index.get_level_values("arm") or ref not in s.index.get_level_values("arm"):
                continue
            wa, wb = s.xs(a, level="arm"), s.xs(ref, level="arm")
            idx = wa.index.intersection(wb.index)
            d = (wa.loc[idx] - wb.loc[idx]).dropna()
            if len(d) < 10:
                continue
            lb = k in LOWER_BETTER
            win = float((d < 0).mean() if lb else (d > 0).mean())
            p = stats.wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0
            rows.append({"arm": a, "metric": k, "delta": d.mean(),
                         "pct_better": 100 * win, "p": p, "better": win > 0.5})
    paired = pd.DataFrame(rows)
    paired.to_csv(RES / "scorecard_paired.csv", index=False)

    # ---- render means table as an image (with per-arm Δ-vs-base stars) ----
    fig, ax = plt.subplots(figsize=(14.5, 3.3))
    ax.axis("off")
    pmap = {(r.arm, r.metric): r for r in paired.itertuples()}
    cell_text, cell_colors = [], []
    for a in ARMS:
        is_ref = a in ("base", "nem_simple")  # reference rows: neutral, no Δ
        row, colors = [], []
        for k in COLS:
            v = means.loc[a, k]
            txt = "—" if (v != v) else f"{v:.2f}"  # NaN -> em dash
            if k == "LENSdoc":
                # invalid metric — show the number but never color it as a win/loss
                if not is_ref and (a, k) in pmap:
                    pr = pmap[(a, k)]
                    txt += f"\n({'+' if pr.delta >= 0 else ''}{pr.delta:.2f})"
                colors.append("#dddddd")  # grey = excluded from the verdict
            elif not is_ref and (a, k) in pmap:
                pr = pmap[(a, k)]
                star = "***" if pr.p < 1e-3 else "**" if pr.p < 1e-2 else "*" if pr.p < 5e-2 else ""
                txt += f"\n({'+' if pr.delta >= 0 else ''}{pr.delta:.2f}{star})"
                colors.append("#d6f0d6" if pr.better else "#f6d9d9")
            else:
                colors.append("#eeeeee" if is_ref else "#ffffff")
            row.append(txt)
        cell_text.append(row)
        cell_colors.append(colors)
    tbl = ax.table(cellText=cell_text,
                   rowLabels=[LABELS[a] for a in ARMS],
                   colLabels=[PRETTY[k] for k in COLS],
                   cellColours=cell_colors, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 2.1)
    ax.set_title("Per-arm results — all reference-based metrics vs. Newsela v4 "
                 "(↓ = simpler is better; ↑ = higher is better)\n"
                 "cell = mean; (Δ vs baseline, significance); green = beats baseline, red = worse. "
                 "LENS-sent = sentence-aggregated (valid); LENS-doc = whole-article (INVALID — 512-tok truncation, ranks Nemotron last).",
                 fontsize=9.5, pad=14)
    fig.savefig(RES / "scorecard_table.png", dpi=200, bbox_inches="tight")
    fig.savefig(RES / "scorecard_table.pdf", bbox_inches="tight")
    print("wrote scorecard_table.png, scorecard_means.csv, scorecard_paired.csv")

    # ---- two side-by-side Pareto panels: grade vs D-SARI, grade vs Agg-LENS ----
    STYLE = {"base": ("#7f7f7f", "o", 11), "surg": ("#1f6fd6", "*", 22),
             "surg_fprt": ("#8ab6e8", "D", 9), "base_fprt": ("#c44e52", "s", 10),
             "pre": ("#b0b0b0", "v", 10), "NEM": ("#8c2d2d", "*", 20),
             "nem_simple": ("#d98c2b", "P", 13), "nem_simple_rr": ("#b5651d", "X", 13)}
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 6))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.84, bottom=0.12, wspace=0.22)

    LETTER = {"base": "A", "base_fprt": "B", "surg": "C", "surg_fprt": "D", "pre": "E"}

    # --- Nemotron simple-prompt points: grade Δ from nem_rr_suite (absolute
    # grades) minus the per-slug source grade, plus their D-SARI/Agg-LENS. ---
    _suite = pd.read_csv(RES / "nem_rr_suite.csv")
    _v0 = pd.read_csv(RES / "nemotron_lgbm_grades.csv")[["slug", "v0_grade_pred"]].drop_duplicates("slug")
    _s = _suite.merge(_v0, on="slug", how="inner")
    _agnr = pd.read_csv(RES / "agglens_nemrr_v4.csv").pivot(index="slug", columns="arm", values="agglens")
    _dsnr = pd.read_csv(RES / "dsari_nemrr_v4.csv").pivot(index="slug", columns="arm", values="dsari") \
        if (RES / "dsari_nemrr_v4.csv").exists() else None
    NEM_PTS = {  # arm -> (grade_delta series, dsari series, agglens series)
        "nem_simple": (_s["grade_draft"] - _s["v0_grade_pred"],
                       _s["dsari_draft"], _agnr.get("nem_simple")),
        "nem_simple_rr": (_s["grade_surg"] - _s["v0_grade_pred"],
                          _s["dsari_surg"], _agnr.get("nem_simple_rr")),
    }

    def pareto(ax, ymetric, ylabel, title):
        for a in ARMS:
            have = M["gradeDelta"].index.get_level_values("arm")
            havey = M[ymetric].index.get_level_values("arm")
            if a not in have or a not in havey or a not in STYLE:
                continue  # new arms lack grade data -> skip on the grade Pareto
            gx = M["gradeDelta"].xs(a, level="arm")
            gy = M[ymetric].xs(a, level="arm")
            xm, ym = gx.mean(), gy.mean()
            xe = 1.96 * gx.std() / np.sqrt(len(gx))
            ye = 1.96 * gy.std() / np.sqrt(len(gy))
            c, mk, ms = STYLE[a]
            # highlight the proposed method (surg = C) with a bold red ring
            if a == "surg":
                ax.plot(xm, ym, "o", ms=ms + 14, mfc="none", mec="#d11507",
                        mew=2.6, zorder=4)
            ax.errorbar(xm, ym, xerr=xe, yerr=ye, fmt=mk, color=c, ms=ms,
                        mec="black", mew=0.8, capsize=3, lw=1.3, zorder=5,
                        label=LABELS[a])
            # A-E letter label next to each Llama variant
            if a in LETTER:
                ax.annotate(LETTER[a], (xm, ym), textcoords="offset points",
                            xytext=(10, 9), fontsize=11, fontweight="bold",
                            color=("#d11507" if a == "surg" else "#333333"),
                            zorder=6)
        # add the two Nemotron simple-prompt points (headroom arms)
        for a, (gx, dsari, agg) in NEM_PTS.items():
            gy = dsari if ymetric == "DSARI" else agg
            if gy is None:
                continue
            df_ = pd.concat([gx.rename("x"), pd.Series(gy.values, index=gx.index, name="y")
                             if hasattr(gy, "values") else gy.rename("y")], axis=1).dropna()
            if df_.empty:
                continue
            xm, ym = df_["x"].mean(), df_["y"].mean()
            c, mk, ms = STYLE[a]
            ax.errorbar(xm, ym, fmt=mk, color=c, ms=ms, mec="black", mew=0.8,
                        lw=1.3, zorder=5, label=LABELS[a])
        ax.set_xlim(-0.4, -9.4)  # inverted: simpler (more negative) to the right
        ax.set_xlabel("Reading-grade change vs. source (LGBM)   → simpler", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11.5)
        ax.grid(alpha=0.3, ls=":")

    pareto(axL, "DSARI", "D-SARI (vs v4)   → better edit match",
           "A1.  Simplification vs. D-SARI\n(rewards matching human edit operations)")
    pareto(axR, "AggLENS", "Agg-LENS (vs v4)   → closer to human",
           "A2.  Simplification vs. Agg-LENS\n(rewards semantic closeness to human refs)")
    axL.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
    # No in-figure suptitle: the LaTeX caption is the single description.
    fig.subplots_adjust(top=0.90)
    fig.savefig(RES / "thesis_story_pareto2.png", dpi=200)
    fig.savefig(RES / "thesis_story_pareto2.pdf")
    print("wrote thesis_story_pareto2.png")

    # console table
    pd.set_option("display.width", 200)
    print("\n=== per-arm means (vs v4) ===")
    print(means.round(2))


if __name__ == "__main__":
    main()
