"""Score the v3 smoke outputs (4 arms) with the LightGBM grade-level regressor.

Reads all llama3b-*.jsonl files in results/ -- both baseline-* (arm A) and
*surgical* (arms B/C/D) filename families are tolerated by config_label().

Must be run inside the ReaderBench venv:
  readerbench/.venv/bin/python score_lgbm.py
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

EVAL_DIR = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron")
sys.path.insert(0, str(EVAL_DIR))

# Patch feature_extractor.readerbench_features to tolerate None values.
# ReaderBench occasionally returns None for some indices on certain texts;
# without this, predict_grade() blows up with float(None).
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simplification_eval_nemotron"))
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

RESULTS_DIR = (Path(__file__).resolve().parents[1] / "h100_payload_v3/results")
ART_DIR = (Path(__file__).resolve().parents[1] / "h100_payload_v3/newsela_sources")
OUT_CSV = RESULTS_DIR / "lgbm_grades.csv"


def config_label(p: Path) -> str:
    """Compact label for the per-config summary.

    baseline-wf0-wr0-gate0-beam8.jsonl       -> baseline/wf0-wr0-gate0
    surgical-draft_..._surg_..._beam8.jsonl  -> surgical/draft.../surg...
    """
    stem = p.stem
    # Strip the leading "llama3b-<prompt>-" prefix.
    parts = stem.split("-")
    # parts[0]="llama3b", parts[1]="simple", parts[2]=family ("baseline"|"surgical"|"presurgical")
    if len(parts) >= 3:
        family = parts[2]
        rest = "-".join(parts[3:])
        return f"{family}/{rest}"
    return stem


def main() -> None:
    files = sorted(RESULTS_DIR.glob("llama3b-*.jsonl"))
    if not files:
        print(f"No JSONLs found in {RESULTS_DIR}", file=sys.stderr)
        sys.exit(1)
    print(f"found {len(files)} files", file=sys.stderr)

    rows = []
    v0_cache: dict[str, float] = {}

    for fpath in files:
        cfg = config_label(fpath)
        print(f"\n=== {fpath.name} ===\n    config: {cfg}", file=sys.stderr)
        for i, line in enumerate(fpath.read_text().splitlines(), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            slug = r["slug"]
            out_text = r["output_text"]
            print(f"  [{i}] {slug}: predicting...", file=sys.stderr, flush=True)
            try:
                g_gen = predict_grade(out_text)
            except Exception as e:
                print(f"    ERROR on output: {e}", file=sys.stderr)
                g_gen = float("nan")
            if slug not in v0_cache:
                v0_path = ART_DIR / f"{slug}.en.0.txt"
                if v0_path.exists():
                    v0_text = v0_path.read_text(encoding="utf-8").strip()
                    try:
                        v0_cache[slug] = predict_grade(v0_text)
                    except Exception as e:
                        print(f"    ERROR on v0: {e}", file=sys.stderr)
                        v0_cache[slug] = float("nan")
                else:
                    v0_cache[slug] = float("nan")
            g_v0 = v0_cache[slug]
            delta = g_gen - g_v0
            rows.append({
                "config": cfg,
                "filename": fpath.name,
                "slug": slug,
                "w_fprt": r.get("w_fprt"),
                "w_rr": r.get("w_rr"),
                "gate": r.get("entropy_threshold"),
                "mode": r.get("mode"),
                "v0_grade_pred": g_v0,
                "gen_grade_pred": g_gen,
                "grade_delta": delta,
                "source_words": r.get("source_words"),
                "output_words": r.get("output_words"),
                "gate_rate": r.get("gate_rate"),
            })
            print(f"    v0={g_v0:.2f}  gen={g_gen:.2f}  delta={delta:+.2f}", file=sys.stderr)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT_CSV}", file=sys.stderr)

    print("\n=== Summary: mean LGBM-predicted grade per config ===")
    print(f"{'config':<70} {'n':>3} {'mean_v0':>8} {'mean_gen':>8} {'mean_delta':>10}  (negative delta = simpler than source)")
    by_cfg: dict[str, list[dict]] = {}
    for r in rows:
        by_cfg.setdefault(r["config"], []).append(r)
    # Sort by mean_delta ascending so the most-simplified arm is on top.
    summary = []
    for cfg, items in by_cfg.items():
        mv0 = statistics.mean(x["v0_grade_pred"] for x in items if x["v0_grade_pred"] == x["v0_grade_pred"])
        mgen = statistics.mean(x["gen_grade_pred"] for x in items if x["gen_grade_pred"] == x["gen_grade_pred"])
        mdelta = statistics.mean(x["grade_delta"] for x in items if x["grade_delta"] == x["grade_delta"])
        summary.append((cfg, len(items), mv0, mgen, mdelta))
    summary.sort(key=lambda r: r[4])  # ascending delta -> most simplified first
    for cfg, n, mv0, mgen, mdelta in summary:
        print(f"{cfg:<70} {n:>3} {mv0:>8.2f} {mgen:>8.2f} {mdelta:>+10.2f}")


if __name__ == "__main__":
    main()
