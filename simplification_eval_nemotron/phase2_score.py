"""Phase 2: score every Nemotron output in outputs/generated/ against the
two metadata-grade-closest human references. One CSV row per article is
written immediately so a crash doesn't lose progress.

Metrics: SARI (HF evaluate), LENS (lens-metric on MPS), sentence-aligned
BERTScore vs references (max over the 2) and vs source, doc-level BERTScore
vs source (diagnostic), FKGL on generated text, length ratio, alignment %.

Run from the rb venv:
  readerbench/.venv/bin/python phase2_score.py
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import traceback
from pathlib import Path

import pandas as pd
import textstat

from bertscore_aligned import aligned_bertscore, doc_bertscore

REPO = Path(__file__).resolve().parents[1]
META_CSV = REPO / "newsela_article_corpus_2016-01-29" / "articles_metadata.csv"
OUT_DIR = REPO / "simplification_eval_nemotron" / "outputs"
SAMPLE = OUT_DIR / "stories_1000.txt"

# Per-language paths and modules — populated in main() via --lang.
ART_DIR: Path
GEN_DIR: Path
RESULTS_CSV: Path
SCORE_FAIL_CSV: Path
LANG: str = "en"
predict_grade = None  # type: ignore


def _configure_lang(lang: str) -> None:
    global ART_DIR, GEN_DIR, RESULTS_CSV, SCORE_FAIL_CSV, LANG, predict_grade
    LANG = lang
    if lang == "en":
        from feature_extractor import predict_grade as _pg
        ART_DIR = REPO / "newsela_exploration" / "splits_with_5v" / "en_all"
        GEN_DIR = OUT_DIR / "generated"
        RESULTS_CSV = OUT_DIR / "full_run_results.csv"
        SCORE_FAIL_CSV = OUT_DIR / "phase2_failures.csv"
    elif lang == "ro":
        from feature_extractor_ro import predict_grade as _pg
        ART_DIR = REPO / "newsela_exploration" / "splits_with_5v" / "ro_all"
        GEN_DIR = OUT_DIR / "generated_ro"
        RESULTS_CSV = OUT_DIR / "full_run_results_ro.csv"
        SCORE_FAIL_CSV = OUT_DIR / "phase2_failures_ro.csv"
    else:
        raise ValueError(f"Unknown lang: {lang}")
    predict_grade = _pg

# Column order for the results CSV.
FIELDS = [
    "slug",
    "v0_grade", "predicted_grade_nemotron",
    "ref_versions", "ref_grades",
    "n_words_v0", "n_words_gen", "length_ratio",
    "sari", "lens", "lens_per_ref",
    "bertscore_refs_F1", "bertscore_refs_F1_raw",
    "bertscore_refs_P", "bertscore_refs_R",
    "bertscore_refs_n_pairs", "bertscore_refs_pct_hyp_aligned",
    "bertscore_src_F1", "bertscore_src_F1_raw", "bertscore_src_pct_hyp_aligned",
    "bertscore_src_doc_F1",
    "fkgl_gen",
    "gen_chars",
    "scored_at",
]


def load_done_slugs() -> set[str]:
    if not RESULTS_CSV.exists():
        return set()
    try:
        df = pd.read_csv(RESULTS_CSV, usecols=["slug"])
        return set(df["slug"].astype(str))
    except Exception:
        return set()


def append_row(row: dict) -> None:
    write_header = not RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def append_failure(slug: str, err: Exception) -> None:
    SCORE_FAIL_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not SCORE_FAIL_CSV.exists()
    with SCORE_FAIL_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["slug", "error", "traceback"])
        if write_header:
            w.writeheader()
        w.writerow({
            "slug": slug,
            "error": repr(err),
            "traceback": "".join(traceback.format_exception(type(err), err, err.__traceback__))[-800:],
        })


def pick_two_closest(predicted_grade: float, grades: dict[int, float]) -> list[int]:
    return sorted(grades, key=lambda v: abs(grades[v] - predicted_grade))[:2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="Score at most N articles this run.")
    ap.add_argument("--lang", choices=["en", "ro"], default="en",
                    help="Scoring language. 'ro' uses RO booster, xlm-roberta-large "
                         "BERTScore, multilingual mpnet alignment, and SKIPS LENS.")
    args = ap.parse_args()
    _configure_lang(args.lang)
    print(f"Lang: {LANG} | art_dir: {ART_DIR.name} | gen_dir: {GEN_DIR.name} | "
          f"results: {RESULTS_CSV.name}", flush=True)

    slugs = SAMPLE.read_text(encoding="utf-8").strip().splitlines()
    have_gen = {p.stem.split(".")[0] for p in GEN_DIR.glob(f"*.{LANG}.nemotron.txt")}
    done = load_done_slugs()

    # Process slugs in the sample order, filter to ones with generation present
    # and not yet scored.
    todo = []
    for s in slugs:
        if s not in have_gen:
            continue
        if s in done:
            continue
        todo.append(s)
    if args.limit:
        todo = todo[: args.limit]

    print(f"Sample size: {len(slugs)} | generated: {len(have_gen)} | "
          f"already scored: {len(done)} | todo this run: {len(todo)}", flush=True)
    if not todo:
        return

    # Load LENS once — English only. LENS has no Romanian support.
    use_mps = False
    lens_model = None
    if LANG == "en":
        print("Loading LENS (one-time)...", flush=True)
        from lens import LENS, download_model
        import torch
        lens_ckpt = download_model("davidheineman/lens")
        lens_model = LENS(lens_ckpt, rescale=True)
        use_mps = torch.backends.mps.is_available()
        print(f"LENS loaded. MPS={use_mps}", flush=True)
    else:
        print("Skipping LENS (no Romanian support).", flush=True)

    # SARI once.
    import evaluate
    sari_metric = evaluate.load("sari")
    def sari_doc(src: str, hyp: str, refs: list[str]) -> float:
        out = sari_metric.compute(sources=[src], predictions=[hyp], references=[refs])
        return float(out["sari"])

    # Grade-level metadata for reference picking. Newsela metadata is per-article,
    # so EN and RO share the same grade-level labels (RO is the EN translation).
    meta = pd.read_csv(META_CSV)
    meta_pick = meta[meta["language"] == "en"]
    grade_lookup = {(r.slug, int(r.version)): float(r.grade_level)
                    for r in meta_pick.itertuples(index=False)}

    t_start = time.time()
    n_ok = 0
    n_failed = 0
    times: list[float] = []
    for i, slug in enumerate(todo, start=1):
        t0 = time.time()
        try:
            v0 = (ART_DIR / f"{slug}.{LANG}.0.txt").read_text(encoding="utf-8").strip()
            gen = (GEN_DIR / f"{slug}.{LANG}.nemotron.txt").read_text(encoding="utf-8").strip()
            refs_full = {v: (ART_DIR / f"{slug}.{LANG}.{v}.txt").read_text(encoding="utf-8").strip()
                         for v in (1, 2, 3, 4)}
            grades = {v: grade_lookup[(slug, v)] for v in (1, 2, 3, 4)}

            # Grade prediction
            g_pred = predict_grade(gen)
            chosen = pick_two_closest(g_pred, grades)
            chosen_text = [refs_full[v] for v in chosen]

            # SARI
            sari_score = sari_doc(v0, gen, chosen_text)

            # LENS — EN only.
            if lens_model is not None:
                lens_data = [{"src": v0.lower(), "mt": gen.lower(), "ref": r.lower()} for r in chosen_text]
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

            # BERTScore vs each chosen ref → take max F1
            bs_per_ref = [aligned_bertscore(gen, r, lang=LANG) for r in chosen_text]
            bs_ref_best = max(bs_per_ref, key=lambda d: d["F1"])

            # BERTScore vs source (aligned + doc)
            bs_src = aligned_bertscore(gen, v0, lang=LANG)
            bs_src_doc = doc_bertscore(gen, v0, lang=LANG)

            # FKGL: textstat's English FKGL formula doesn't apply to Romanian,
            # so we use the LightGBM grade prediction as the readability number
            # for ro and store FKGL as NaN.
            if LANG == "en":
                fkgl_gen = float(textstat.flesch_kincaid_grade(gen))
            else:
                fkgl_gen = float("nan")
            length_ratio = len(gen.split()) / max(len(v0.split()), 1)

            row = {
                "slug": slug,
                "v0_grade": grade_lookup[(slug, 0)],
                "predicted_grade_nemotron": round(g_pred, 4),
                "ref_versions": ",".join(str(v) for v in chosen),
                "ref_grades": ",".join(str(grades[v]) for v in chosen),
                "n_words_v0": len(v0.split()),
                "n_words_gen": len(gen.split()),
                "length_ratio": round(length_ratio, 4),
                "sari": round(sari_score, 4),
                "lens": round(lens_mean, 4),
                "lens_per_ref": json.dumps([round(s, 4) for s in lens_scores]),
                "bertscore_refs_F1": round(bs_ref_best["F1"], 4),
                "bertscore_refs_F1_raw": round(bs_ref_best["F1_raw"], 4),
                "bertscore_refs_P": round(bs_ref_best["P"], 4),
                "bertscore_refs_R": round(bs_ref_best["R"], 4),
                "bertscore_refs_n_pairs": bs_ref_best["n_pairs_aligned"],
                "bertscore_refs_pct_hyp_aligned": round(bs_ref_best["pct_hyp_aligned"], 4),
                "bertscore_src_F1": round(bs_src["F1"], 4),
                "bertscore_src_F1_raw": round(bs_src["F1_raw"], 4),
                "bertscore_src_pct_hyp_aligned": round(bs_src["pct_hyp_aligned"], 4),
                "bertscore_src_doc_F1": round(bs_src_doc["F1"], 4),
                "fkgl_gen": round(fkgl_gen, 2),
                "gen_chars": len(gen),
                "scored_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            append_row(row)
            n_ok += 1
            dt = time.time() - t0
            times.append(dt)
            if i % 10 == 0 or i == len(todo):
                avg = sum(times[-20:]) / max(len(times[-20:]), 1)
                eta_s = avg * (len(todo) - i)
                wall = time.time() - t_start
                print(f"  [{i}/{len(todo)}] OK   {slug:30s}  "
                      f"sari={sari_score:5.1f} lens={lens_mean:5.1f} bsR={bs_ref_best['F1']:.3f}  "
                      f"recent_avg={avg:4.1f}s  wall={wall/60:5.1f}m  ETA={eta_s/60:5.1f}m", flush=True)
        except Exception as e:
            n_failed += 1
            append_failure(slug, e)
            print(f"  [{i}/{len(todo)}] FAIL {slug}  {repr(e)[:200]}", flush=True)

    print(f"\nPhase 2 done. ok={n_ok}, failed={n_failed}, wall={(time.time()-t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
