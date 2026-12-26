"""
Build a multihead training dataset from EMTeC fixations.

For each (text_id, word_index) produce:
  - aoi_text        word string
  - fprt            mean first-pass reading time across subjects (ms)
  - rr              fraction of subjects who ever regressed back to this word (0..1)

Aggregation: per-trial measure, then mean across subjects, matching the
paper's GazeTextDataset.load convention. Outputs a per-text JSONL with the
full word sequence and parallel label arrays.

Splits: 80/10/10 by text_id (random with fixed seed). Z-score normalization
stats for FPRT computed on the training split and saved.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR / "emtec" / "raw"
OUT_DIR = SCRIPT_DIR / "data"
SEED = 42


def first_pass_gaze_duration(trial: pd.DataFrame) -> pd.Series:
    """Per-word FPRT for one trial. word_id is the AOI index."""
    words = trial["word_id"].to_numpy()
    durs = trial["fixation_duration"].to_numpy()
    out: dict[int, float] = {}
    fp_active = None
    fp_sum = 0.0
    seen_max = -1
    for w, d in zip(words, durs):
        w = int(w)
        if w > seen_max:
            if fp_active is not None and fp_active not in out:
                out[fp_active] = fp_sum
            fp_active = w
            fp_sum = float(d)
            seen_max = w
        elif w == fp_active:
            fp_sum += float(d)
        else:
            if fp_active is not None and fp_active not in out:
                out[fp_active] = fp_sum
            fp_active = None
            fp_sum = 0.0
    if fp_active is not None and fp_active not in out:
        out[fp_active] = fp_sum
    return pd.Series(out, name="fprt")


def regressed_to(trial: pd.DataFrame) -> pd.Series:
    """Binary per-word: was this word the target of any regression?
    A regression is a fixation whose word_id is strictly less than the running
    max of previously seen word_ids. The landing word_id is the regressed-to
    word."""
    words = trial["word_id"].to_numpy()
    targets = set()
    seen_max = -1
    for w in words:
        w = int(w)
        if w < seen_max:
            targets.add(w)
        if w > seen_max:
            seen_max = w
    return pd.Series(
        {w: 1.0 for w in targets},
        name="rr",
    )


def build_per_text(fix: pd.DataFrame, stim: pd.DataFrame) -> list[dict]:
    fix = fix.sort_values(["subject_id", "text_id", "TRIAL_ID", "fixation_index"])

    # Per-trial measures
    fprt_rows = []
    rr_rows = []
    for (text_id, subject_id, trial_id), trial in fix.groupby(
        ["text_id", "subject_id", "TRIAL_ID"], observed=True
    ):
        fprt = first_pass_gaze_duration(trial)
        rr = regressed_to(trial)
        for w, v in fprt.items():
            fprt_rows.append((text_id, subject_id, int(w), float(v)))
        for w, v in rr.items():
            rr_rows.append((text_id, subject_id, int(w), float(v)))

    fprt_df = pd.DataFrame(fprt_rows, columns=["text_id", "subject_id", "word_id", "fprt"])
    rr_df = pd.DataFrame(rr_rows, columns=["text_id", "subject_id", "word_id", "rr"])

    # For RR, missing means "not regressed to" (0). Reindex over all subjects
    # who saw this text x all word_ids that appear in the stimulus.
    # For simplicity: fraction = n_subjects_regressed_to / n_subjects_who_saw_text.
    n_subj_per_text = (
        fix.groupby("text_id")["subject_id"].nunique().rename("n_subjects")
    )

    fprt_mean = fprt_df.groupby(["text_id", "word_id"])["fprt"].mean().reset_index()
    rr_sum = rr_df.groupby(["text_id", "word_id"])["rr"].sum().reset_index()
    rr_sum = rr_sum.merge(n_subj_per_text, on="text_id")
    rr_sum["rr"] = rr_sum["rr"] / rr_sum["n_subjects"]
    rr_mean = rr_sum[["text_id", "word_id", "rr"]]

    # Stimulus words
    stim = stim.drop_duplicates("text_id")
    out = []
    for _, srow in stim.iterrows():
        text_id = srow["text_id"]
        text = str(srow["gen_seq_trunc"]).strip()
        words = text.split()
        n = len(words)

        fprt_arr = [0.0] * n
        rr_arr = [0.0] * n

        f_sub = fprt_mean[fprt_mean["text_id"] == text_id]
        for _, r in f_sub.iterrows():
            wid = int(r["word_id"])
            if 0 <= wid < n:
                fprt_arr[wid] = float(r["fprt"])

        r_sub = rr_mean[rr_mean["text_id"] == text_id]
        for _, r in r_sub.iterrows():
            wid = int(r["word_id"])
            if 0 <= wid < n:
                rr_arr[wid] = float(r["rr"])

        out.append({
            "text_id": text_id,
            "text": text,
            "words": words,
            "fprt": fprt_arr,
            "rr": rr_arr,
        })
    return out


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True, parents=True)
    fix = pd.read_csv(RAW_DIR / "fixations-corrected.csv", sep="\t")
    fix = fix[fix["word"] != "."].copy()
    fix["text_id"] = (
        fix["model"].astype(str) + "_" + fix["decoding_strategy"].astype(str) + "_" + fix["item_id"].astype(str)
    )
    stim = pd.read_csv(RAW_DIR / "stimuli.csv", sep="\t")
    stim["text_id"] = (
        stim["model"].astype(str) + "_" + stim["decoding_strategy"].astype(str) + "_" + stim["item_id"].astype(str)
    )

    print(f"loaded {len(fix)} fixations across {fix['text_id'].nunique()} texts, {fix['subject_id'].nunique()} subjects")
    per_text = build_per_text(fix, stim)
    print(f"built {len(per_text)} per-text records")

    # Split by text_id
    text_ids = sorted({r["text_id"] for r in per_text})
    rng = random.Random(SEED)
    rng.shuffle(text_ids)
    n = len(text_ids)
    n_train = int(0.9 * n)
    train_ids = set(text_ids[:n_train])
    dev_ids = set(text_ids[n_train:])

    splits = {"train": train_ids, "dev": dev_ids}
    for name, ids in splits.items():
        rows = [r for r in per_text if r["text_id"] in ids]
        with open(OUT_DIR / f"{name}.jsonl", "w") as fout:
            for r in rows:
                fout.write(json.dumps(r) + "\n")
        print(f"{name}: {len(rows)} texts")

    # Z-score stats for FPRT, computed on non-zero (fixated) train words to
    # match what the gaze head will actually see at non-skipped positions.
    train_rows = [r for r in per_text if r["text_id"] in train_ids]
    all_fprt = np.concatenate([np.array(r["fprt"]) for r in train_rows])
    nz = all_fprt[all_fprt > 0]
    fprt_stats = {
        "mean_nonzero": float(nz.mean()),
        "std_nonzero": float(nz.std()),
        "mean_all": float(all_fprt.mean()),
        "std_all": float(all_fprt.std()),
    }
    all_rr = np.concatenate([np.array(r["rr"]) for r in train_rows])
    rr_stats = {
        "mean": float(all_rr.mean()),
        "std": float(all_rr.std()),
        "frac_words_ever_regressed": float((all_rr > 0).mean()),
    }
    with open(OUT_DIR / "stats.json", "w") as fout:
        json.dump({"fprt": fprt_stats, "rr": rr_stats}, fout, indent=2)
    print("stats:", json.dumps({"fprt": fprt_stats, "rr": rr_stats}, indent=2))


if __name__ == "__main__":
    main()
