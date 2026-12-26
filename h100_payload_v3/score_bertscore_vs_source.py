"""Compute BERTScore-vs-source (F1) for every (arm, slug) pair, including Nemotron.

Document-level BERTScore (roberta-large, lang=en), output vs v0 source.
This is meaning preservation: how much of the source semantics survived.

Writes results/bertscore_vs_source.csv with rows for all 6 v3 arms + Nemotron.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "h100_payload_v3" / "results"
ART_DIR = REPO / "newsela_exploration" / "splits_with_5v" / "en_all"
NEM_DIR = REPO / "simplification_eval_nemotron" / "outputs" / "generated"
OUT = RES / "bertscore_vs_source.csv"


def collect_pairs() -> list[tuple[str, str, str, str]]:
    """Returns (config, filename, slug, hyp_text) for every output to score."""
    pairs = []
    for fpath in sorted(RES.glob("llama3b-*.jsonl")):
        cfg_parts = fpath.stem.split("-")
        family = cfg_parts[2] if len(cfg_parts) >= 3 else fpath.stem
        rest = "-".join(cfg_parts[3:])
        cfg = f"{family}/{rest}"
        for line in fpath.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            pairs.append((cfg, fpath.name, r["slug"], r["output_text"]))
    # Nemotron — use the same slug set
    v3_slugs = sorted({p[2] for p in pairs})
    for slug in v3_slugs:
        f = NEM_DIR / f"{slug}.en.nemotron.txt"
        if f.exists():
            pairs.append(("nemotron-ultra", f.name, slug,
                          f.read_text(encoding="utf-8").strip()))
    return pairs


def main():
    pairs = collect_pairs()
    print(f"{len(pairs)} (arm, slug) pairs to score", file=sys.stderr, flush=True)

    import torch
    from bert_score import BERTScorer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading BERTScorer (roberta-large, device={device})...",
          file=sys.stderr, flush=True)
    scorer = BERTScorer(model_type="roberta-large", num_layers=17,
                        lang="en", rescale_with_baseline=False, device=device)

    # Cache source texts
    src_cache: dict[str, str] = {}
    def src(slug):
        if slug not in src_cache:
            src_cache[slug] = (ART_DIR / f"{slug}.en.0.txt").read_text(encoding="utf-8").strip()
        return src_cache[slug]

    BATCH = 16
    rows = []
    t0 = time.time()
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        cands = [c[3] for c in chunk]
        refs = [src(c[2]) for c in chunk]
        with torch.no_grad():
            P, R, F1 = scorer.score(cands, refs, batch_size=BATCH)
        for (cfg, fn, slug, _), p, r, f in zip(chunk, P.tolist(), R.tolist(), F1.tolist()):
            rows.append({"config": cfg, "filename": fn, "slug": slug,
                         "bertscore_src_P": p, "bertscore_src_R": r,
                         "bertscore_src_F1": f})
        done = i + len(chunk)
        if done % 80 == 0 or done == len(pairs):
            rate = done / (time.time() - t0)
            eta = (len(pairs) - done) / rate
            print(f"  {done}/{len(pairs)}  ({rate:.1f}/s  eta {eta/60:.1f} min)",
                  file=sys.stderr, flush=True)

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {OUT}", file=sys.stderr)

    import statistics
    by_cfg: dict[str, list[float]] = {}
    for r in rows: by_cfg.setdefault(r["config"], []).append(r["bertscore_src_F1"])
    print("\n=== BERTScore-vs-source F1 (higher = more meaning preserved) ===")
    rank = sorted(by_cfg.items(), key=lambda kv: -statistics.mean(kv[1]))
    for cfg, vs in rank:
        print(f"  {cfg[:60]:60s} n={len(vs):3d} mean={statistics.mean(vs):.4f} "
              f"median={statistics.median(vs):.4f}")


if __name__ == "__main__":
    main()
