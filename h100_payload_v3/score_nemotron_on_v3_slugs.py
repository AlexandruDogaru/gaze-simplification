"""Score the existing Nemotron-70B simplifications on the 200 v3 slugs.

Re-uses the same predict_grade / SARI / LENS pipeline as
score_lgbm.py + score_sari_lens.py so the numbers are directly comparable.

Inputs:  outputs/generated/<slug>.en.nemotron.txt   (Nemotron simplifications)
         splits_with_5v/en_all/<slug>.en.{0..4}.txt  (source + references)
         articles_metadata.csv                       (grade levels)
Outputs:
  results/nemotron_lgbm_grades.csv
  results/nemotron_sari_lens.csv
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import pandas as pd

EVAL_DIR = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron")
sys.path.insert(0, str(EVAL_DIR))

# Patch readerbench_features same way score_sari_lens.py does (None tolerance).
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
NEM_GEN_DIR = EVAL_DIR / "outputs" / "generated"
ART_DIR = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
META_CSV = (Path(__file__).resolve().parents[1] / "newsela_article_corpus_2016-01-29/articles_metadata.csv")

OUT_LGBM = RESULTS_DIR / "nemotron_lgbm_grades.csv"
OUT_SARI_LENS = RESULTS_DIR / "nemotron_sari_lens.csv"


def get_v3_slugs() -> list[str]:
    df = pd.read_csv(RESULTS_DIR / "sari_lens.csv")
    return sorted(df["slug"].unique())


def pick_two_closest(predicted_grade: float, grades: dict[int, float]) -> list[int]:
    return sorted(grades, key=lambda v: abs(grades[v] - predicted_grade))[:2]


def main() -> None:
    slugs = get_v3_slugs()
    print(f"Scoring Nemotron on {len(slugs)} v3 slugs", file=sys.stderr)
    missing = [s for s in slugs if not (NEM_GEN_DIR / f"{s}.en.nemotron.txt").exists()]
    if missing:
        print(f"WARNING: {len(missing)} missing Nemotron files (e.g. {missing[:3]})",
              file=sys.stderr)
    slugs = [s for s in slugs if (NEM_GEN_DIR / f"{s}.en.nemotron.txt").exists()]
    print(f"Will score {len(slugs)} slugs", file=sys.stderr)

    # Metric loaders (mirror score_sari_lens.py).
    import evaluate
    print("Loading SARI...", file=sys.stderr, flush=True)
    sari_metric = evaluate.load("sari")
    def sari_doc(src: str, hyp: str, refs: list[str]) -> float:
        out = sari_metric.compute(sources=[src], predictions=[hyp], references=[refs])
        return float(out["sari"])

    lens_model = None
    try:
        import torch
        use_mps = torch.backends.mps.is_available()
        print(f"Loading LENS (MPS={use_mps})...", file=sys.stderr, flush=True)
        from lens import LENS, download_model
        ckpt = download_model("davidheineman/lens")
        lens_model = LENS(ckpt, rescale=True)
    except Exception as e:
        print(f"LENS unavailable ({e!r}); SARI only.", file=sys.stderr)
        use_mps = False

    meta = pd.read_csv(META_CSV)
    meta_en = meta[meta["language"] == "en"]
    grade_lookup: dict[tuple[str, int], float] = {
        (r.slug, int(r.version)): float(r.grade_level)
        for r in meta_en.itertuples(index=False)
    }

    lgbm_rows: list[dict] = []
    sl_rows: list[dict] = []

    refs_cache: dict[str, dict[int, str]] = {}
    grades_cache: dict[str, dict[int, float]] = {}
    v0_text_cache: dict[str, str] = {}
    v0_grade_cache: dict[str, float] = {}

    for i, slug in enumerate(slugs, 1):
        t0 = time.time()
        hyp = (NEM_GEN_DIR / f"{slug}.en.nemotron.txt").read_text(encoding="utf-8").strip()
        try:
            if slug not in v0_text_cache:
                v0_text_cache[slug] = (ART_DIR / f"{slug}.en.0.txt").read_text(encoding="utf-8").strip()
                refs_cache[slug] = {
                    v: (ART_DIR / f"{slug}.en.{v}.txt").read_text(encoding="utf-8").strip()
                    for v in (1, 2, 3, 4)
                }
                grades_cache[slug] = {v: grade_lookup[(slug, v)] for v in (1, 2, 3, 4)}
                v0_grade_cache[slug] = predict_grade(v0_text_cache[slug])
            v0 = v0_text_cache[slug]
            refs = refs_cache[slug]
            grades = grades_cache[slug]
            g_v0 = v0_grade_cache[slug]

            g_pred = predict_grade(hyp)
            chosen = pick_two_closest(g_pred, grades)
            chosen_text = [refs[v] for v in chosen]

            sari = sari_doc(v0, hyp, chosen_text)

            if lens_model is not None:
                lens_data = [{"src": v0.lower(), "mt": hyp.lower(), "ref": r.lower()} for r in chosen_text]
                pred = lens_model.model.predict(
                    lens_data,
                    batch_size=1,
                    devices=[0] if use_mps else None,
                    accelerator="mps" if use_mps else "auto",
                    num_workers=0,
                    progress_bar=False,
                )
                lens_scores = [s * 100 for s in pred.scores]
                lens_mean = sum(lens_scores) / len(lens_scores)
            else:
                lens_scores = []
                lens_mean = float("nan")

            dt = time.time() - t0
            if i % 25 == 0 or i <= 3:
                print(f"  [{i}/{len(slugs)}] {slug}: g_pred={g_pred:.2f} "
                      f"SARI={sari:.2f} LENS={lens_mean:.2f}  ({dt:.1f}s)",
                      file=sys.stderr, flush=True)

            lgbm_rows.append({
                "config": "nemotron-70b",
                "filename": f"{slug}.en.nemotron.txt",
                "slug": slug,
                "w_fprt": None, "w_rr": None, "gate": None, "mode": "nemotron",
                "v0_grade_pred": g_v0,
                "gen_grade_pred": g_pred,
                "grade_delta": g_pred - g_v0,
                "source_words": len(v0.split()),
                "output_words": len(hyp.split()),
                "gate_rate": None,
            })
            sl_rows.append({
                "config": "nemotron-70b",
                "filename": f"{slug}.en.nemotron.txt",
                "slug": slug,
                "g_pred": g_pred,
                "ref_versions": "+".join(f"v{v}" for v in chosen),
                "ref_grades": "+".join(f"{grades[v]:.1f}" for v in chosen),
                "sari": sari,
                "lens_mean": lens_mean,
                "lens_scores": ",".join(f"{s:.2f}" for s in lens_scores),
                "output_words": len(hyp.split()),
                "source_words": len(v0.split()),
                "elapsed_s_score": round(dt, 1),
            })
        except Exception as e:
            import traceback
            print(f"  [{i}] {slug}: ERROR {e!r}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_LGBM, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lgbm_rows[0].keys()))
        w.writeheader(); w.writerows(lgbm_rows)
    with open(OUT_SARI_LENS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sl_rows[0].keys()))
        w.writeheader(); w.writerows(sl_rows)
    print(f"\nwrote {OUT_LGBM}\nwrote {OUT_SARI_LENS}", file=sys.stderr)

    import statistics
    sari_vals = [r["sari"] for r in sl_rows if r["sari"] == r["sari"]]
    lens_vals = [r["lens_mean"] for r in sl_rows if r["lens_mean"] == r["lens_mean"]]
    delta_vals = [r["grade_delta"] for r in lgbm_rows if r["grade_delta"] == r["grade_delta"]]
    print(f"\n=== Nemotron-70B on {len(slugs)} v3 slugs ===")
    print(f"  SARI  mean={statistics.mean(sari_vals):.2f} median={statistics.median(sari_vals):.2f}")
    print(f"  LENS  mean={statistics.mean(lens_vals):.2f} median={statistics.median(lens_vals):.2f}")
    print(f"  Δ grade mean={statistics.mean(delta_vals):+.2f}")


if __name__ == "__main__":
    main()
