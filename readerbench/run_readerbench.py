#!/usr/bin/env python3
"""
Run ReaderBench (EN, word2vec coca) on a directory of .txt articles.

Output: one CSV row per article. Columns:
  filename, slug, version, grade_level, <one column per RB index>

Features:
  - Resumable: skips files already present in the output CSV (matched by filename).
  - Frequent checkpoints (default every 10 articles).
  - Optional parallel workers (--workers N) — each worker handles a disjoint
    shard of filenames and writes to its own shard CSV; merge with --merge.

Usage (run from readerbench):

  # single process, resumable
  ./.venv/bin/python run_readerbench.py \
      --input newsela_exploration/splits_with_5v/en_all \
      --out   ./outputs/en_all_readerbench.csv

  # N parallel worker shards (run each in its own terminal/bg)
  ./.venv/bin/python run_readerbench.py --input <dir> --out ./outputs/en_all.csv \
      --workers 4 --worker-id 0
  ... --worker-id 1, 2, 3 in parallel ...
  # then merge:
  ./.venv/bin/python run_readerbench.py --merge ./outputs/en_all.csv
"""
import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).parent
REPO = BASE.parent
RB_ROOT = BASE / "ReaderBench"
sys.path.insert(0, str(RB_ROOT))

DEFAULT_METADATA = REPO / "newsela_article_corpus_2016-01-29" / "articles_metadata.csv"
DEFAULT_CHECKPOINT = 10

FNAME_RE = re.compile(r"^(?P<slug>.+)\.(?P<lang>[a-z]{2})\.(?P<version>\d+)\.txt$")


def parse_filename(name: str):
    m = FNAME_RE.match(name)
    if not m:
        return None
    return m.group("slug"), m.group("lang"), int(m.group("version"))


def shard_path(out: Path, worker_id: int, workers: int) -> Path:
    if workers <= 1:
        return out
    return out.with_name(f"{out.stem}.shard{worker_id}of{workers}{out.suffix}")


def load_done(path: Path) -> set:
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path, usecols=["filename"])
    except Exception:
        return set()
    return set(df["filename"].astype(str))


def merge_shards(out: Path):
    """Concatenate <out>.shard*of*.csv into <out> and report."""
    shards = sorted(out.parent.glob(f"{out.stem}.shard*of*{out.suffix}"))
    if not shards:
        print(f"No shards found matching {out.stem}.shard*of*{out.suffix}")
        return
    parts = [pd.read_csv(s) for s in shards]
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset=["filename"], keep="last")
    df.to_csv(out, index=False)
    print(f"Merged {len(shards)} shards -> {out}  ({len(df)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, help="Directory of .txt files")
    ap.add_argument("--out", type=Path, help="Output CSV path")
    ap.add_argument("--metadata", type=Path, default=DEFAULT_METADATA,
                    help="articles_metadata.csv for grade_level lookup")
    ap.add_argument("--limit", type=int, default=None, help="Stop after N files (smoke)")
    ap.add_argument("--checkpoint", type=int, default=DEFAULT_CHECKPOINT,
                    help=f"Write CSV every N processed articles (default {DEFAULT_CHECKPOINT})")
    ap.add_argument("--workers", type=int, default=1,
                    help="Total worker count for sharded parallel runs")
    ap.add_argument("--worker-id", type=int, default=0,
                    help="This worker's index in [0, workers).")
    ap.add_argument("--merge", type=Path, default=None,
                    help="Merge shard CSVs for the given --out path and exit.")
    ap.add_argument("--verbose", action="store_true",
                    help="Print per-article progress and ReaderBench INFO logs "
                         "(default is compact: only setup/checkpoint/error/summary lines).")
    ap.add_argument("--lang", default="en", choices=["en", "ro"],
                    help="Language: en (word2vec coca) or ro (word2vec readme).")
    args = ap.parse_args()

    # Quiet by default: silence ReaderBench's INFO logger (it prints once per article).
    if not args.verbose:
        import logging
        logging.getLogger("rb.utils.rblogger").setLevel(logging.WARNING)
        logging.getLogger("rb").setLevel(logging.WARNING)

    if args.merge:
        merge_shards(args.merge)
        return

    if not args.input or not args.out:
        ap.error("--input and --out are required (unless using --merge)")

    if args.workers < 1 or not (0 <= args.worker_id < args.workers):
        ap.error("--worker-id must be in [0, --workers)")

    # Heavy imports deferred so --merge / --help stay fast
    from rb.core.lang import Lang
    from rb.core.document import Document
    from rb.complexity.complexity_index import compute_indices
    from rb.similarity.vector_model import VectorModelType
    from rb.similarity.vector_model_factory import create_vector_model
    from rb.cna.cna_graph import CnaGraph

    # grade_level lookup
    grade_lookup = {}
    if args.metadata and args.metadata.exists():
        meta = pd.read_csv(args.metadata)
        for r in meta.itertuples(index=False):
            grade_lookup[(r.slug, int(r.version))] = float(r.grade_level)
        print(f"Loaded {len(grade_lookup)} grade_level entries from {args.metadata.name}", flush=True)
    else:
        print(f"NOTE: metadata not found at {args.metadata}; grade_level will be NaN", flush=True)

    out_path = shard_path(args.out, args.worker_id, args.workers)
    done = load_done(out_path)
    if done:
        print(f"Resume: {len(done)} files already in {out_path.name}, skipping them", flush=True)

    all_files = sorted(p for p in args.input.glob("*.txt") if p.is_file())
    if args.workers > 1:
        all_files = [p for i, p in enumerate(all_files) if i % args.workers == args.worker_id]
        print(f"Worker {args.worker_id}/{args.workers}: {len(all_files)} files in this shard", flush=True)
    if args.limit:
        all_files = all_files[: args.limit]

    todo = [f for f in all_files if f.name not in done]
    total = len(all_files)
    print(f"Found {total} .txt files; {len(todo)} to process; writing -> {out_path}", flush=True)

    if args.lang == "en":
        rb_lang = Lang.EN
        corpus = "coca"
    else:
        rb_lang = Lang.RO
        corpus = "readme"
    print(f"Loading {args.lang.upper()} word2vec ({corpus})...", flush=True)
    w2v_model = create_vector_model(rb_lang, VectorModelType.from_str("word2vec"), corpus)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_records = []          # rows produced this session
    processed = len(done)     # absolute progress
    since_checkpoint = 0

    def flush():
        """Append new rows to the on-disk CSV (preserving union of columns)."""
        if not new_records:
            return
        new_df = pd.DataFrame(new_records)
        if out_path.exists():
            old = pd.read_csv(out_path)
            combined = pd.concat([old, new_df], ignore_index=True, sort=False)
        else:
            combined = new_df
        combined = combined.drop_duplicates(subset=["filename"], keep="last")
        combined.to_csv(out_path, index=False)
        print(f"  ...checkpoint @ {len(combined)}/{total}", flush=True)
        new_records.clear()

    try:
        for f in todo:
            parsed = parse_filename(f.name)
            if not parsed:
                print(f"[{processed+1}/{total}] SKIP (bad name): {f.name}", flush=True)
                continue
            slug, _, version = parsed
            grade = grade_lookup.get((slug, version), float("nan"))

            try:
                text = f.read_text(encoding="utf-8").strip()
            except UnicodeDecodeError as e:
                # Some Newsela RO files contain stray non-UTF-8 bytes. Recover
                # the rest of the file instead of crashing the whole worker.
                print(f"  WARN bad utf-8 in {f.name} ({e}); re-reading with errors='replace'", flush=True)
                text = f.read_text(encoding="utf-8", errors="replace").strip()
            if not text:
                print(f"[{processed+1}/{total}] EMPTY: {f.name}", flush=True)
                processed += 1
                continue

            processed += 1
            if args.verbose:
                print(f"[{processed}/{total}] RB-{args.lang.upper()}: {slug}.v{version} grade={grade}", flush=True)
            try:
                doc = Document(lang=rb_lang, text=text)
                cna = CnaGraph(docs=doc, models=[w2v_model])
                compute_indices(doc=doc, cna_graph=cna)
                rec = {
                    "filename": f.name,
                    "slug": slug,
                    "version": version,
                    "grade_level": grade,
                }
                for key, val in doc.indices.items():
                    rec[str(key)] = val
                new_records.append(rec)
                since_checkpoint += 1
            except Exception as e:
                print(f"  ERROR {f.name}: {e}", file=sys.stderr, flush=True)

            if since_checkpoint >= args.checkpoint:
                flush()
                since_checkpoint = 0
    finally:
        flush()

    if out_path.exists():
        final = pd.read_csv(out_path)
        meta_cols = {"filename", "slug", "version", "grade_level"}
        n_features = sum(1 for c in final.columns if c not in meta_cols)
        print(f"\n-> {out_path}  ({len(final)} texts, {n_features} RB features)", flush=True)


if __name__ == "__main__":
    main()
