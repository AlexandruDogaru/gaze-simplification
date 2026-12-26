"""
Pairwise correlations across reading measures on the Romanian corpus
(corrected_sorted.csv). Same question as correlate_measures.py for EMTeC:
does a doc-level regression-rate head carry signal independent of FPRT?

Per-word measures are already in the CSV. We aggregate per trial
(participant x text), then average across participants per text.

Aggregation convention:
  - FPRT, RPD_exc, RBRT, RRT, FRT: mean over FIXATED words only (>0).
    Mixing skipped (0) into the mean conflates first-pass-skipping with
    first-pass-reading-time, which are different constructs.
  - RR, FPF, skipped: mean over ALL words (rate-style measures).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
RO_CSV = (Path(__file__).resolve().parents[1] / "gaze-guided-generation-own/corrected_sorted.csv")
OUT_DIR = SCRIPT_DIR / "out"


def _mean_nonzero(s: pd.Series) -> float:
    s = s[s > 0]
    return float(s.mean()) if len(s) else 0.0


def per_trial(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pid, text), g in df.groupby(["participant_id", "text_name"], observed=True):
        rows.append(
            {
                "participant_id": pid,
                "text_name": text,
                "n_words": len(g),
                "skipping_rate": float(g["skipped"].mean()),
                "regression_rate": float(g["RR"].mean()),
                "first_pass_fixation_rate": float(g["FPF"].mean()),
                "mean_fprt": _mean_nonzero(g["FPRT"]),
                "mean_rpd_exc": _mean_nonzero(g["RPD_exc"]),
                "mean_rbrt": _mean_nonzero(g["RBRT"]),
                "mean_rrt": _mean_nonzero(g["RRT"]),
                "mean_frt": _mean_nonzero(g["FRT"]),
                "mean_tft": _mean_nonzero(g["TFT"]),
                "mean_ffd": _mean_nonzero(g["FFD"]),
                "mean_word_len": float(g["word"].str.len().mean()),
            }
        )
    return pd.DataFrame(rows)


def per_text(trials: pd.DataFrame) -> pd.DataFrame:
    return (
        trials.groupby("text_name")
        .agg(
            n_participants=("participant_id", "nunique"),
            n_words=("n_words", "first"),
            mean_fprt=("mean_fprt", "mean"),
            mean_rpd_exc=("mean_rpd_exc", "mean"),
            mean_rbrt=("mean_rbrt", "mean"),
            mean_rrt=("mean_rrt", "mean"),
            mean_frt=("mean_frt", "mean"),
            mean_tft=("mean_tft", "mean"),
            mean_ffd=("mean_ffd", "mean"),
            regression_rate=("regression_rate", "mean"),
            skipping_rate=("skipping_rate", "mean"),
            first_pass_fixation_rate=("first_pass_fixation_rate", "mean"),
            mean_word_len=("mean_word_len", "first"),
        )
        .reset_index()
    )


def correlations(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = df[cols].dropna()
    return sub.corr(method="pearson"), sub.corr(method="spearman")


def headline(pear: pd.DataFrame, level: str) -> str:
    pairs = [
        ("mean_fprt", "mean_rpd_exc"),
        ("mean_fprt", "regression_rate"),
        ("mean_rpd_exc", "regression_rate"),
        ("mean_fprt", "mean_rbrt"),
        ("regression_rate", "mean_rbrt"),
        ("mean_fprt", "skipping_rate"),
        ("regression_rate", "skipping_rate"),
        ("mean_fprt", "mean_word_len"),
    ]
    out = [f"[{level}] pairwise Pearson correlations:"]
    for a, b in pairs:
        out.append(f"  {a:24s} vs {b:24s} r = {pear.loc[a, b]:+.3f}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(RO_CSV)
    trials = per_trial(df)
    texts = per_text(trials)
    trials.to_csv(OUT_DIR / "ro_per_trial_measures.csv", index=False)
    texts.to_csv(OUT_DIR / "ro_per_text_measures.csv", index=False)

    cols = [
        "mean_fprt",
        "mean_rpd_exc",
        "mean_rbrt",
        "regression_rate",
        "skipping_rate",
        "mean_word_len",
        "mean_ffd",
        "mean_tft",
    ]

    # Per-trial: 95 x 12 = ~1140 rows. Big-N signal but conflates between- and
    # within-text variance.
    pear_trial, spear_trial = correlations(trials, cols)
    pear_trial.to_csv(OUT_DIR / "ro_correlations_pearson_trial.csv")
    spear_trial.to_csv(OUT_DIR / "ro_correlations_spearman_trial.csv")

    # Per-text: 12 rows. Tiny-N but this is the comparable level to EMTeC.
    pear_text, spear_text = correlations(texts, cols)
    pear_text.to_csv(OUT_DIR / "ro_correlations_pearson_text.csv")
    spear_text.to_csv(OUT_DIR / "ro_correlations_spearman_text.csv")

    print(f"n_trials = {len(trials)}, n_texts = {len(texts)}, n_participants = {df['participant_id'].nunique()}")
    print(headline(pear_trial, "per-trial"))
    print()
    print(headline(pear_text, "per-text (n=12)"))
    if args.verbose:
        print()
        print("per-trial matrix:")
        print(pear_trial.round(3).to_string())
        print()
        print("per-text matrix:")
        print(pear_text.round(3).to_string())


if __name__ == "__main__":
    main()
