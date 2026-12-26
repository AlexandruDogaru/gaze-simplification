"""Aggregate the Romanian per-participant eye-tracking CSV into per-word labels,
mirroring the English EMTeC preparation (modeling/dataset.py).

English recipe (replicated):
  1. clamp outliers at +/- z=3 on the RAW per-(participant,word) values,
  2. aggregate per word = mean across participants (groupby text,word_idx),
  3. (normalization happens at train time using TRAIN mean/std).

Two targets, two separate models (not a double head):
  FPRT  -> continuous first-pass reading time (ms). regression.
  RR    -> per-word REGRESSION RATE = fraction of readers who regressed
           (mean of the 0/1 RR column over participants). continuous 0-1.
           This is the same continuous per-word RR signal the surgical scorer
           consumes; trained with MSE so R^2 is well-defined (English RR head
           likewise regressed a normalized label, not pure binary BCE).

Writes ro_chapter/gaze_ro/ro_words.parquet  (one row per (text, word_idx)):
  text_name, word_idx, word, fprt, rr_rate, n_readers
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CSV = (Path(__file__).resolve().parents[2] / "gaze-guided-generation-own/corrected_sorted.csv")
OUT = Path(__file__).resolve().parent / "ro_words.parquet"
OUTLIER_Z = 3.0


def clamp_outliers(s: pd.Series, z: float) -> pd.Series:
    """Clamp (not drop) values beyond +/-z SDs to the nearest in-range value —
    matches modeling/dataset.py."""
    m, sd = s.mean(), s.std()
    if sd == 0:
        return s
    zs = (s - m) / sd
    hi = s[zs <= z].max()
    lo = s[zs >= -z].min()
    out = s.copy()
    out[zs > z] = hi
    out[zs < -z] = lo
    return out


def main() -> None:
    df = pd.read_csv(CSV)
    print(f"loaded {len(df)} reader-word rows, {df.participant_id.nunique()} participants, "
          f"{df.text_name.nunique()} texts", flush=True)

    # FPRT: clamp outliers on raw ms (skipped words have FPRT 0 — keep, they are
    # real "not first-pass-fixated" signal, same as EMTeC's gaze_label of 0).
    df["FPRT_clamped"] = clamp_outliers(df["FPRT"].astype(float), OUTLIER_Z)

    # aggregate per word (mean across readers)
    grp = df.groupby(["text_name", "word_idx"], sort=False)
    words = grp.agg(
        word=("word", "first"),
        fprt=("FPRT_clamped", "mean"),
        rr_rate=("RR", "mean"),          # fraction of readers who regressed
        n_readers=("RR", "size"),
    ).reset_index()

    words.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}: {len(words)} words across {words.text_name.nunique()} texts")
    print(f"  FPRT (ms): mean {words.fprt.mean():.1f}  sd {words.fprt.std():.1f}  "
          f"range [{words.fprt.min():.0f}, {words.fprt.max():.0f}]")
    print(f"  RR-rate  : mean {words.rr_rate.mean():.3f}  sd {words.rr_rate.std():.3f}  "
          f"range [{words.rr_rate.min():.3f}, {words.rr_rate.max():.3f}]")
    print(f"  words/text: {words.groupby('text_name').size().describe()[['min','mean','max']].round(0).to_dict()}")


if __name__ == "__main__":
    main()
