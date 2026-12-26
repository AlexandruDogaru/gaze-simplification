#!/usr/bin/env python3
"""Clean a raw ReaderBench feature CSV.

Recipe (reproduces en_all_readerbench_clean.csv from en_all_readerbench.csv):
  1. Coerce every feature column to numeric (non-numeric cells -> NaN).
     This drops mixed-type cols like Max(IntraParCoh / Par) which RB sometimes
     emits as the bool True instead of a float.
  2. Drop feature columns that contain any NaN after coercion.
  3. Drop feature columns that are constant (nunique <= 1) — zero-variance
     features carry no information. This is most of the SD(.../Doc) family
     (std-dev of a single doc is always 0) and language-specific dependency
     relations absent from this corpus.
  4. Keep the meta columns (filename, slug, version, grade_level) untouched.

Articles that errored during processing (e.g. PageRank convergence failures on
pros/cons debate articles) were already skipped at extract time and aren't in
the raw CSV, so no row-level filtering is needed here.

Usage:
  ./.venv/bin/python clean_csv.py outputs/ro_all_readerbench.csv
  -> writes outputs/ro_all_readerbench_clean.csv
"""
import argparse
from pathlib import Path
import pandas as pd

META = ["filename", "slug", "version", "grade_level"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path, help="Raw ReaderBench CSV to clean")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output path (default: <csv>_clean.csv)")
    args = ap.parse_args()

    out = args.out or args.csv.with_name(args.csv.stem + "_clean" + args.csv.suffix)

    df = pd.read_csv(args.csv, low_memory=False)
    feat = [c for c in df.columns if c not in META]
    print(f"Input: {args.csv}  rows={len(df)}  feat_cols={len(feat)}")

    num = df[feat].apply(pd.to_numeric, errors="coerce")
    has_nan = [c for c in feat if num[c].isna().any()]
    after_nan = [c for c in feat if c not in set(has_nan)]
    constant = [c for c in after_nan if num[c].nunique() <= 1]
    keep = [c for c in feat if c not in set(has_nan) and c not in set(constant)]

    print(f"  dropped {len(has_nan)} cols with NaN/non-numeric values")
    print(f"  dropped {len(constant)} constant (zero-variance) cols")
    print(f"  keeping {len(keep)} feature cols")

    clean = pd.concat([df[META], num[keep]], axis=1)
    clean.to_csv(out, index=False)
    print(f"-> {out}  rows={len(clean)}  cols={len(clean.columns)}")


if __name__ == "__main__":
    main()
