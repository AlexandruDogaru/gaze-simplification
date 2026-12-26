"""LGBM grade for the pre_only arm (RR-surgical on source, no FPRT step).

Scores `pre_source_text` from the variant-E jsonl with the ReaderBench LGBM
grade regressor. Reuses v0 source grades already computed in lgbm_grades.csv,
so only the 200 pre_only texts are predicted.

Must be run inside the ReaderBench venv:
  readerbench/.venv/bin/python score_preonly_lgbm.py

Writes results/preonly_lgbm.csv (resumable: skips slugs already present).
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

EVAL_DIR = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron")
sys.path.insert(0, str(EVAL_DIR))

# Same None-tolerant ReaderBench patch as score_lgbm.py.
import feature_extractor as _fe


def _safe_rb(text):
    from rb.core.lang import Lang
    from rb.core.document import Document
    from rb.complexity.complexity_index import compute_indices
    from rb.cna.cna_graph import CnaGraph
    en_w2v = _fe._get_rb_model()
    doc = Document(lang=Lang.EN, text=text)
    cna = CnaGraph(docs=doc, models=[en_w2v])
    compute_indices(doc=doc, cna_graph=cna)
    out = {}
    for k, v in doc.indices.items():
        try:
            out[str(k)] = float(v) if v is not None else float("nan")
        except (TypeError, ValueError):
            out[str(k)] = float("nan")
    return out


_fe.readerbench_features = _safe_rb

from feature_extractor import predict_grade  # noqa: E402

RES = (Path(__file__).resolve().parents[1] / "h100_payload_v3/results")
E_JSONL = RES / ("llama3b-presurgical-pre-window1-tf0.2-fk2-ck8-mr0.15-it1"
                 "_phase2_minimal-wfm2-wr0-gate1-beam8.jsonl")
OUT_CSV = RES / "preonly_lgbm.csv"
FIELDS = ["arm", "slug", "v0_grade_pred", "gen_grade_pred", "grade_delta"]


def main() -> None:
    # v0 grades already computed for all 200 slugs — reuse.
    v0: dict[str, float] = {}
    with open(RES / "lgbm_grades.csv") as f:
        for r in csv.DictReader(f):
            v0.setdefault(r["slug"], float(r["v0_grade_pred"]))

    done: set[str] = set()
    if OUT_CSV.exists():
        with open(OUT_CSV) as f:
            done = {r["slug"] for r in csv.DictReader(f)}
        print(f"resuming: {len(done)} slugs already scored", file=sys.stderr)

    recs = [json.loads(l) for l in E_JSONL.read_text().splitlines() if l.strip()]
    mode = "a" if done else "w"
    with open(OUT_CSV, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            w.writeheader()
        for i, r in enumerate(recs, 1):
            slug = r["slug"]
            if slug in done:
                continue
            print(f"  [{i}/{len(recs)}] {slug}", file=sys.stderr, flush=True)
            try:
                g = predict_grade(r["pre_source_text"].strip())
            except Exception as e:
                print(f"    ERROR: {e}", file=sys.stderr)
                g = float("nan")
            gv0 = v0.get(slug, float("nan"))
            w.writerow({"arm": "pre_only", "slug": slug, "v0_grade_pred": gv0,
                        "gen_grade_pred": g, "grade_delta": g - gv0})
            f.flush()

    with open(OUT_CSV) as f:
        rows = [r for r in csv.DictReader(f)]
    deltas = [float(r["grade_delta"]) for r in rows
              if r["grade_delta"] == r["grade_delta"] and r["grade_delta"] != "nan"]
    print(f"\npre_only: n={len(deltas)}  mean grade Δ = {statistics.mean(deltas):+.2f} "
          f"(surg C is about -5.7, base A about -3.4)")


if __name__ == "__main__":
    main()
