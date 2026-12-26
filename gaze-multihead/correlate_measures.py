"""
Pairwise correlations across reading measures on EMTeC.

Question: if we add a document-level head (regression rate) on top of the
paper's word-level FPRT head, does it carry independent signal?

Outputs:
- per-word measures aggregated per text (mean across subjects, then across words)
- per-text measures (regression rate, skipping rate, mean go-past, etc.)
- pairwise Pearson + Spearman correlation matrix
- a small summary table to stdout

Run from gaze-multihead/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR / "emtec" / "raw"
OUT_DIR = SCRIPT_DIR / "out"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    fix = pd.read_csv(RAW_DIR / "fixations-corrected.csv", sep="\t")
    stim = pd.read_csv(RAW_DIR / "stimuli.csv", sep="\t")

    # Drop fixations not on any stimulus word
    fix = fix[fix["word"] != "."].copy()

    fix["text_id"] = (
        fix["model"].astype(str)
        + "_"
        + fix["decoding_strategy"].astype(str)
        + "_"
        + fix["item_id"].astype(str)
    )
    stim["text_id"] = (
        stim["model"].astype(str)
        + "_"
        + stim["decoding_strategy"].astype(str)
        + "_"
        + stim["item_id"].astype(str)
    )

    # Ensure within-trial ordering
    fix = fix.sort_values(["subject_id", "text_id", "TRIAL_ID", "fixation_index"])
    return fix, stim


# ---------- per-trial reading measures ----------


def trial_measures(trial: pd.DataFrame) -> dict[str, float]:
    """Per-trial (one subject, one text) aggregate measures."""
    words = trial["word_id"].to_numpy()
    durs = trial["fixation_duration"].to_numpy()

    n_fix = len(words)
    if n_fix == 0:
        return {}

    # Regressions: a fixation whose word_id is lower than the running max so far.
    running_max = np.maximum.accumulate(words)
    is_regression = words < np.concatenate([[words[0]], running_max[:-1]])
    n_reg = int(is_regression.sum())

    # First-pass gaze duration (FPRT) per word: sum of consecutive fixations on a
    # word from when it is first reached, until the gaze leaves it for the first
    # time (whether by advancing or regressing).
    fprt = {}
    fp_active = None
    fp_sum = 0.0
    seen_max = -1
    for w, d in zip(words, durs):
        if w > seen_max:
            # First time landing on a new further word: any prior FP block closes.
            if fp_active is not None and fp_active not in fprt:
                fprt[fp_active] = fp_sum
            fp_active = int(w)
            fp_sum = float(d)
            seen_max = int(w)
        elif w == fp_active:
            fp_sum += float(d)
        else:
            # Either we advanced to a word we'd already first-passed, or we
            # regressed. Close the current FP block if open.
            if fp_active is not None and fp_active not in fprt:
                fprt[fp_active] = fp_sum
            fp_active = None
            fp_sum = 0.0
    if fp_active is not None and fp_active not in fprt:
        fprt[fp_active] = fp_sum

    mean_fprt = float(np.mean(list(fprt.values()))) if fprt else 0.0

    # Regression-path duration excluding first pass (RPD_exc) per word: time
    # spent regressing back from this word and rereading earlier material,
    # before fixation returns to a position >= this word.
    # We approximate per-word and then aggregate.
    rpd_exc_per_word: dict[int, float] = {}
    i = 0
    n = len(words)
    while i < n:
        w = int(words[i])
        # advance to next fixation
        j = i + 1
        # Look for a regression launched from this fixation: i.e. next fixation
        # has word_id < w. If so, accumulate durations of all following fixations
        # until we return to word_id >= w.
        if j < n and words[j] < w:
            acc = 0.0
            while j < n and words[j] < w:
                acc += float(durs[j])
                j += 1
            rpd_exc_per_word[w] = rpd_exc_per_word.get(w, 0.0) + acc
        i += 1

    mean_rpd_exc = (
        float(np.mean(list(rpd_exc_per_word.values()))) if rpd_exc_per_word else 0.0
    )

    n_unique_words = int(pd.unique(words).size)
    # Skipping rate: fraction of stimulus words never fixated.
    # We don't know total stimulus length here -- caller will fold this in.

    total_dur = float(durs.sum())

    return {
        "n_fixations": n_fix,
        "n_regressions": n_reg,
        "regression_rate": n_reg / n_fix,
        "mean_fprt": mean_fprt,
        "mean_rpd_exc": mean_rpd_exc,
        "n_words_fixated": n_unique_words,
        "total_fix_duration": total_dur,
        "mean_fix_duration": total_dur / n_fix,
    }


# ---------- aggregation ----------


def per_text_measures(fix: pd.DataFrame, stim: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # Group by (subject, text_id, TRIAL_ID) -> one trial
    grouped = fix.groupby(["subject_id", "text_id", "TRIAL_ID"], observed=True)
    for (subject_id, text_id, trial_id), trial in grouped:
        m = trial_measures(trial)
        if not m:
            continue
        m["subject_id"] = subject_id
        m["text_id"] = text_id
        rows.append(m)
    per_trial = pd.DataFrame(rows)

    # Stimulus-side doc features
    stim_cols = [
        "text_id",
        "text_length",
        "avg_word_freq",
        "avg_zip_freq",
        "avg_word_length",
        "flesch_kincaid",
        "gunning_fog",
        "dale_chall",
    ]
    stim_small = stim[stim_cols].drop_duplicates("text_id")

    # Mean across subjects per text
    agg = (
        per_trial.groupby("text_id")
        .agg(
            mean_fprt=("mean_fprt", "mean"),
            mean_rpd_exc=("mean_rpd_exc", "mean"),
            regression_rate=("regression_rate", "mean"),
            mean_fix_duration=("mean_fix_duration", "mean"),
            total_fix_duration=("total_fix_duration", "mean"),
            n_words_fixated=("n_words_fixated", "mean"),
        )
        .reset_index()
    )
    out = agg.merge(stim_small, on="text_id", how="left")

    # Skipping rate from stimulus text length
    out["skipping_rate"] = 1.0 - (out["n_words_fixated"] / out["text_length"])
    return out


# ---------- correlations ----------


def correlation_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [
        "mean_fprt",        # word-level head (paper)
        "mean_rpd_exc",     # word-level syntactic head (proposed)
        "regression_rate",  # doc-level head (proposed)
        "mean_fix_duration",
        "skipping_rate",
        "avg_word_length",
        "avg_zip_freq",
        "flesch_kincaid",
        "gunning_fog",
        "dale_chall",
    ]
    sub = df[cols].dropna()
    pear = sub.corr(method="pearson")
    spear = sub.corr(method="spearman")
    return pear, spear


def headline(pear: pd.DataFrame) -> str:
    pairs = [
        ("mean_fprt", "mean_rpd_exc"),
        ("mean_fprt", "regression_rate"),
        ("mean_rpd_exc", "regression_rate"),
        ("mean_fprt", "avg_word_length"),
        ("mean_fprt", "avg_zip_freq"),
        ("regression_rate", "flesch_kincaid"),
    ]
    lines = ["headline pairwise Pearson correlations:"]
    for a, b in pairs:
        r = pear.loc[a, b]
        lines.append(f"  {a:24s} vs {b:18s} r = {r:+.3f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true", help="print per-text rows")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    fix, stim = load()
    per_text = per_text_measures(fix, stim)
    per_text.to_csv(OUT_DIR / "per_text_measures.csv", index=False)

    pear, spear = correlation_tables(per_text)
    pear.to_csv(OUT_DIR / "correlations_pearson.csv")
    spear.to_csv(OUT_DIR / "correlations_spearman.csv")

    n_texts = len(per_text)
    print(f"n_texts = {n_texts}")
    print(headline(pear))
    if args.verbose:
        print()
        print(per_text.describe().T[["mean", "std", "min", "max"]].to_string())


if __name__ == "__main__":
    main()
