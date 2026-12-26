"""Score the selection-ablation arms and emit the reviewer-facing table.

Uses the paper's own D-SARI (vendored in dsari.py) and the same FKGL
heuristic, so numbers here are directly comparable with Table 1.

Metrics per arm:
  D-SARI     reference-based, the paper's headline metric.
             Default --refs 4 matches Table 1 (33.31 -> 33.51).
  FKGL       readability of the output
  len ratio  output words / draft words -- catches "simpler by deletion"
  BERTScore-vs-draft (optional, --bertscore) -- faithfulness to the draft

Also reports, for every arm, the paired Wilcoxon vs the DRAFT (no second
pass) and vs the RANDOM arm. The second comparison is the one reviewers
actually asked for: it isolates the selector from the act of rewriting.

Usage:
  python score_ablation.py --results results
  python score_ablation.py --results results --bertscore
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

# The paper's D-SARI, vendored into this payload so the scorer is
# self-contained (dsari.py reproduces Table 1: 33.31 -> 33.51 at refs=v4).
from dsari import dsari_doc

# Newsela source (v0) + reference (v4) texts. The 400 files this ablation
# needs travel with the payload in refs/, so the scorer works on the box with
# no extra setup; --art-dir still points at a full en_all corpus if you want
# other reference versions.
DEFAULT_ART = Path(__file__).resolve().parent / "refs"

_WORD = re.compile(r"[A-Za-z']+")


def _syllables(word: str) -> int:
    word = word.lower()
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups)
    if word.endswith("e") and n > 1:
        n -= 1
    return max(n, 1)


def fkgl(text: str) -> float:
    words = _WORD.findall(text)
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not words or not sents:
        return 0.0
    return (0.39 * (len(words) / len(sents))
            + 11.8 * (sum(_syllables(w) for w in words) / len(words))
            - 15.59)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--art-dir", default=str(DEFAULT_ART))
    ap.add_argument("--refs", default="4",
                    help="Newsela reference version(s). The paper's Table 1 "
                         "(33.31 -> 33.51) uses v4 alone; '2,3' and '3,4' "
                         "reproduce the appendix variants.")
    ap.add_argument("--lang", default="ro",
                    help="Language tag in the reference filenames "
                         "({slug}.<lang>.<v>.txt).")
    ap.add_argument("--bertscore", action="store_true",
                    help="Also compute BERTScore F1 of output vs draft (needs GPU).")
    ap.add_argument("--out", default="results/ablation_table.csv")
    args = ap.parse_args()

    refs = tuple(int(v) for v in args.refs.split(","))
    art = Path(args.art_dir)
    if not art.is_dir():
        sys.exit(f"Reference dir not found: {art}\n"
                 "Expected the bundled refs/ next to this script, or pass "
                 "--art-dir /path/to/en_all")

    files = sorted(glob.glob(str(Path(args.results) / "ablation-*.jsonl")))
    if not files:
        sys.exit(f"No ablation-*.jsonl in {args.results}")

    # arm -> slug -> (output_text, draft_text, n_selected, n_sentences)
    arms: dict[str, dict[str, tuple]] = {}
    for f in files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            arms.setdefault(r["selector"], {})[r["slug"]] = (
                r["output_text"], r["draft_text"], r["n_selected"], r["n_sentences"],
            )

    # The draft itself is a zero-rewrite arm, reconstructed from any file.
    any_arm = next(iter(arms.values()))
    arms["draft"] = {s: (v[1], v[1], 0, v[3]) for s, v in any_arm.items()}

    slugs = sorted(set.intersection(*(set(v) for v in arms.values())))
    print(f"[scoring] {len(arms)} arms x {len(slugs)} common slugs, refs=v{refs}")

    rows = []
    cache: dict[str, tuple[str, list[str]]] = {}
    for arm in sorted(arms):
        for slug in slugs:
            out_text, draft_text, n_sel, n_sent = arms[arm][slug]
            if slug not in cache:
                try:
                    src = (art / f"{slug}.{args.lang}.0.txt").read_text(encoding="utf-8").strip()
                    rr = [(art / f"{slug}.{args.lang}.{v}.txt").read_text(encoding="utf-8").strip()
                          for v in refs]
                except FileNotFoundError:
                    continue
                cache[slug] = (src, rr)
            src, rr = cache[slug]
            per_ref = [dsari_doc(src, out_text, ref) for ref in rr]
            rows.append({
                "arm": arm, "slug": slug,
                "dsari": sum(p["dsari"] for p in per_ref) / len(per_ref),
                "fkgl": fkgl(out_text),
                "out_words": len(out_text.split()),
                "draft_words": len(draft_text.split()),
                "len_ratio": len(out_text.split()) / max(len(draft_text.split()), 1),
                "n_selected": n_sel, "n_sentences": n_sent,
            })

    if args.bertscore:
        _add_bertscore(rows, arms, slugs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[wrote] {out_path} ({len(rows)} rows)")

    _report(rows, bertscore=args.bertscore)


def _add_bertscore(rows, arms, slugs) -> None:
    from bert_score import BERTScorer
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    scorer = BERTScorer(lang="en", rescale_with_baseline=True, device=dev)
    by_arm: dict[str, list] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm, rs in by_arm.items():
        cands = [arms[arm][r["slug"]][0] for r in rs]
        refs_ = [arms[arm][r["slug"]][1] for r in rs]
        _, _, f1 = scorer.score(cands, refs_, batch_size=16)
        for r, v in zip(rs, f1.tolist()):
            r["bertscore_vs_draft"] = v


def _report(rows, *, bertscore: bool) -> None:
    import pandas as pd
    from scipy import stats

    df = pd.DataFrame(rows)
    cols = ["dsari", "fkgl", "len_ratio", "n_selected"]
    if bertscore:
        cols.insert(3, "bertscore_vs_draft")

    print("\n=== Ablation: mean per arm ===")
    print(df.groupby("arm")[cols].mean().round(3).sort_values("dsari", ascending=False))

    wide_d = df.pivot(index="slug", columns="arm", values="dsari")
    wide_f = df.pivot(index="slug", columns="arm", values="fkgl")

    def paired(a: str, b: str, wide) -> str:
        if a not in wide or b not in wide:
            return f"{a} vs {b}: missing"
        d = (wide[a] - wide[b]).dropna()
        if d.abs().sum() == 0:
            return f"{a:>10} - {b:<10}: identical"
        p = stats.wilcoxon(d).pvalue
        return (f"{a:>10} - {b:<10}: Δ={d.mean():+7.3f}  "
                f"wins={(d > 0).sum():3d}/{len(d)}  p={p:.2e}")

    for label, wide, better in (("D-SARI", wide_d, "higher"), ("FKGL", wide_f, "lower")):
        print(f"\n=== Paired Wilcoxon on {label} ({better} is better) ===")
        print("-- every arm vs the DRAFT (does a second pass help at all?) --")
        for arm in sorted(a for a in wide.columns if a != "draft"):
            print("  " + paired(arm, "draft", wide))
        if "random" in wide.columns:
            print("-- every arm vs RANDOM (does the SELECTOR matter?) --")
            for arm in sorted(a for a in wide.columns if a not in ("draft", "random")):
                print("  " + paired(arm, "random", wide))


if __name__ == "__main__":
    main()
