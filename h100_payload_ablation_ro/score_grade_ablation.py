"""Predicted-grade scoring for the ROMANIAN selection-ablation arms.

The paper's headline effect is a *predicted grade* drop (-2.24 for RGSR over
the baseline), so the ablation has to be reported on that metric too, not
only on D-SARI. This script runs the same LightGBM + ReaderBench grade
predictor (RO booster, ReaderBench-RO indices) over every ablation arm
and emits the same
paired-Wilcoxon-vs-random table as score_ablation.py.

MUST run in the ReaderBench venv, from the simplification_eval_nemotron dir
(that is where resources/ro/models/readme lives):

  cd simplification_eval_nemotron
  readerbench/.venv/bin/python \
      h100_payload_ablation/score_grade_ablation.py \
      --results /path/to/results_pilot   # RO

Runs on CPU; ~0.1-0.3 s per document after a ~10 s model load, so a full
9-arm x 200-doc sweep is roughly an hour, unattended.

Writes <results>/grade_table.csv with one row per (arm, slug).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

EVAL_DIR = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron")
RB_DIR = (Path(__file__).resolve().parents[1] / "readerbench/ReaderBench")
DEFAULT_ART = Path(__file__).resolve().parent / "refs"
LANG_TAG = "ro"


def setup_predictor():
    """Wire up predict_grade with a preloaded w2v model and NaN-safe indices.

    Two things the stock feature_extractor does not do for us:
      1. create_vector_model() performs an online version check that fails
         offline and returns None, which later blows up inside CnaGraph with
         'NoneType has no attribute similarity'. We construct Word2Vec
         directly with check_updates=False instead.
      2. ReaderBench returns None for some indices on some texts; float(None)
         raises. We coerce those to NaN (LightGBM handles NaN natively).
    """
    sys.path.insert(0, str(EVAL_DIR))
    sys.path.insert(0, str(RB_DIR))

    import feature_extractor_ro as fe
    from rb.core.lang import Lang
    from rb.similarity.word2vec import Word2Vec

    # RO uses the "readme" corpus, not "coca".
    model = Word2Vec("readme", Lang.RO, 300, check_updates=False)
    fe._get_rb_model = lambda: model

    def _safe_rb(text: str) -> dict:
        from rb.core.document import Document
        from rb.complexity.complexity_index import compute_indices
        from rb.cna.cna_graph import CnaGraph
        doc = Document(lang=Lang.RO, text=text)
        cna = CnaGraph(docs=doc, models=[model])
        compute_indices(doc=doc, cna_graph=cna)
        out = {}
        for k, v in doc.indices.items():
            try:
                out[str(k)] = float(v) if v is not None else float("nan")
            except (TypeError, ValueError):
                out[str(k)] = float("nan")
        return out

    fe.readerbench_features = _safe_rb
    return fe.predict_grade


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="Dir holding ablation-*.jsonl")
    ap.add_argument("--art-dir", default=str(DEFAULT_ART),
                    help="Newsela sources, for the v0 reference grade.")
    ap.add_argument("--lang", default=LANG_TAG,
                    help="Language tag in reference filenames.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    res_dir = Path(args.results)
    out_csv = Path(args.out) if args.out else res_dir / "grade_table.csv"
    art = Path(args.art_dir)

    files = sorted(glob.glob(str(res_dir / "ablation-*.jsonl")))
    if not files:
        sys.exit(f"No ablation-*.jsonl in {res_dir}")

    # arm -> slug -> (output_text, draft_text)
    arms: dict[str, dict[str, tuple[str, str]]] = {}
    for f in files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            arms.setdefault(r["selector"], {})[r["slug"]] = (
                r["output_text"], r["draft_text"],
            )
    # The draft is the zero-rewrite arm, same convention as score_ablation.py.
    any_arm = next(iter(arms.values()))
    arms["draft"] = {s: (v[1], v[1]) for s, v in any_arm.items()}

    slugs = sorted(set.intersection(*(set(v) for v in arms.values())))
    n_pred = len(arms) * len(slugs) + len(slugs)
    print(f"[grade] {len(arms)} arms x {len(slugs)} slugs "
          f"(~{n_pred} predictions); loading ReaderBench...", flush=True)

    predict_grade = setup_predictor()

    # Cache v0 grades: the same source is shared by every arm.
    v0_cache: dict[str, float] = {}

    def grade(text: str) -> float:
        try:
            return predict_grade(text)
        except Exception as e:  # keep going; one bad doc shouldn't kill a sweep
            print(f"    ERROR predict_grade: {e}", file=sys.stderr)
            return float("nan")

    rows = []
    done = 0
    for arm in sorted(arms):
        for slug in slugs:
            out_text, _draft = arms[arm][slug]
            if slug not in v0_cache:
                p = art / f"{slug}.{args.lang}.0.txt"
                v0_cache[slug] = (grade(p.read_text(encoding="utf-8").strip())
                                  if p.exists() else float("nan"))
            g = grade(out_text)
            rows.append({
                "arm": arm, "slug": slug,
                "v0_grade": v0_cache[slug],
                "grade": g,
                "grade_delta": g - v0_cache[slug],
            })
            done += 1
            if args.verbose or done % 50 == 0:
                print(f"  [{done}/{len(arms)*len(slugs)}] {arm}/{slug}", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[wrote] {out_csv} ({len(rows)} rows)")

    _report(rows)


def _report(rows) -> None:
    import pandas as pd
    from scipy import stats

    df = pd.DataFrame(rows)
    print("\n=== Predicted grade per arm (lower = simpler) ===")
    print(df.groupby("arm")[["grade", "grade_delta"]].mean().round(3)
            .sort_values("grade"))

    wide = df.pivot(index="slug", columns="arm", values="grade")

    def paired(a: str, b: str) -> str:
        if a not in wide or b not in wide:
            return f"{a} vs {b}: missing"
        d = (wide[a] - wide[b]).dropna()
        if d.abs().sum() == 0:
            return f"{a:>11} - {b:<11}: identical"
        p = stats.wilcoxon(d).pvalue
        # "wins" = simpler than the comparison arm, i.e. a lower grade.
        return (f"{a:>11} - {b:<11}: Δ={d.mean():+7.3f}  "
                f"wins={(d < 0).sum():3d}/{len(d)}  p={p:.2e}")

    print("\n=== Paired Wilcoxon on predicted grade (negative Δ = simpler) ===")
    print("-- every arm vs the DRAFT (does a second pass help at all?) --")
    for arm in sorted(a for a in wide.columns if a != "draft"):
        print("  " + paired(arm, "draft"))
    if "random" in wide.columns:
        print("-- every arm vs RANDOM (does the SELECTOR matter?) --")
        for arm in sorted(a for a in wide.columns if a not in ("draft", "random")):
            print("  " + paired(arm, "random"))


if __name__ == "__main__":
    main()
