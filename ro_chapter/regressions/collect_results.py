"""Collect the 3 RO regression results into one comparison table + LEMI/FKGL check.

Parses the held-out test metrics from each model's log (logs are tee'd by
run_ro_regressions.sh). Parsing logs rather than the per-fold CSVs avoids a
filename clash: cv_ridge_readerbench.py writes its CSV WITHOUT a _ro suffix,
so reading it could pick up stale English results. The log lines are
unambiguous and non-destructive.

Also computes the LEMI vs FKGL correlation on the RO readability features, to
report whether LEMI (RO-native) tracks FKGL closely.

Writes ro_chapter/regressions/outputs/ro_regression_summary.csv + a plot.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
REPO = HERE.parent.parent
RO_READABILITY = REPO / "newsela_exploration" / "outputs" / "features_ro_readability.parquet"

# metric line format from all three scripts: "  mae        = 0.5608"
METRIC_RE = re.compile(r"^\s*(mae|rmse|r2|within_1)\s*=\s*([-\d.]+)", re.M)


def metrics_from_log(path: Path) -> dict:
    if not path.exists():
        return {}
    text = path.read_text()
    # take the LAST occurrence of each metric (held-out test eval, printed last)
    out = {}
    for m, v in METRIC_RE.findall(text):
        out[m] = float(v)  # later matches overwrite -> final/test block wins
    return out


def main() -> None:
    models = {
        "linear (readability: FKGL+LEMI+surface)": OUT / "linear_ro.log",
        "ridge (ReaderBench-RO, full)": OUT / "ridge_ro.log",
        "lightgbm (ReaderBench-RO, full)": OUT / "lgbm_ro.log",
    }
    rows = []
    for name, log in models.items():
        m = metrics_from_log(log)
        rows.append({"model": name, **m})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ro_regression_summary.csv", index=False)

    print("\n=== Romanian grade-prediction regressions (held-out test) ===")
    print("  data: Google-translated RO Newsela, 1840 articles x 5 levels; "
          "grades from EN originals.\n")
    cols = [c for c in ("mae", "rmse", "r2", "within_1") if c in df.columns]
    print(df[["model", *cols]].to_string(index=False))

    # LEMI vs FKGL correlation
    if RO_READABILITY.exists():
        feats = pd.read_parquet(RO_READABILITY)
        if {"lemi", "fkgl"}.issubset(feats.columns):
            r = feats["lemi"].corr(feats["fkgl"])
            rs = feats["lemi"].corr(feats["fkgl"], method="spearman")
            print(f"\n=== LEMI vs FKGL (RO readability) ===")
            print(f"  Pearson r = {r:.3f}   Spearman = {rs:.3f}   (n={len(feats)})")
            print("  -> LEMI " + ("tracks FKGL closely; usable as the RO-native readability metric."
                                  if abs(r) > 0.7 else
                                  "diverges from FKGL; report both separately."))
            # simple scatter
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(5, 5))
                ax.scatter(feats["fkgl"], feats["lemi"], s=4, alpha=0.3)
                ax.set_xlabel("FKGL (RO)"); ax.set_ylabel("LEMI (RO)")
                ax.set_title(f"LEMI vs FKGL  (Pearson r={r:.2f}, n={len(feats)})")
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(OUT / "lemi_vs_fkgl.png", dpi=150)
                print(f"  wrote {OUT/'lemi_vs_fkgl.png'}")
            except Exception as e:  # noqa: BLE001
                print(f"  (plot skipped: {e})")

    print(f"\nwrote {OUT/'ro_regression_summary.csv'}")


if __name__ == "__main__":
    main()
