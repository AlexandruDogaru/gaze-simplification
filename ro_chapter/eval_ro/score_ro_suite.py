"""Romanian evaluation suite — the VALID RO metric set for the cross-lingual chapter.

Scores any set of RO arm outputs (JSONL, one row per slug with output_text) on:

  FKGL-RO    : Flesch-Kincaid Grade Level with Romanian syllabification
               (textstat.set_lang("ro")). Grade scale, self-contained, no reference.
               LOWER = simpler.
  Gunning Fog: Gunning Fog index, RO syllables. LOWER = simpler.
  SMOG       : SMOG index, RO syllables. LOWER = simpler.
               (Chitez et al. 2024, the LEMI authors, report Gunning Fog and SMOG as
               the closest existing formulas to actual Romanian readability — so these
               three grade-scale formulas are the principled RO readability axis. We do
               NOT compute the real LEMI: its formula is unreleased/still-calibrating;
               and we do NOT use the old z-scored surface composite mislabelled "LEMI".)
  D-SARI     : doc-level SARI (Sun et al. 2021), KEEP/DEL/ADD + length/sentence
               penalties, vs RO Newsela references. Language-agnostic (whitespace
               n-grams). HIGHER = better.
  SARI       : plain SARI (same components, no doc penalties). HIGHER = better.
  BERTScore  : meaning preservation — output vs the v0 SOURCE (mirrors the EN side),
               MULTILINGUAL model (bert-base-multilingual-cased via bert_score
               lang="ro"). HIGHER = more source meaning kept.

DELIBERATELY EXCLUDED (invalid for Romanian — same metric-validity rigor as the EN
chapter): Agg-LENS / LENS (the aligner is BERT_wiki = English-only, and LENS itself is a
RoBERTa trained on English human simplicity ratings — no RO checkpoint or rating data
exists, so the number would be uncalibrated). See the chapter's metric-validity section.

Refs: RO Newsela `ro_sources/<slug>.ro.{v}.txt` (we pass --refs, e.g. 2,3). Source =
`<slug>.ro.0.txt`. D-SARI/SARI/BERTScore average over the given ref levels.

Usage:
  python3 score_ro_suite.py --arms <glob-or-dir> [--refs 2,3] [--smoke N] [--no-bertscore]

  --arms accepts one or more JSONL paths / globs / dirs. Arm label is inferred from
  the filename (see arm_of). Resumable via the per-metric CSVs (re-run skips done rows).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import textstat

# CRITICAL: use Romanian syllabification for every textstat call (syllable_count,
# flesch_kincaid_grade, etc). Without this, textstat uses ENGLISH rules and badly
# UNDERCOUNTS Romanian syllables (e.g. "economiei" -> 1 instead of 5), which corrupts
# 2 of the 3 LEMI terms (avg-syll/word and %long-words). The regression-chapter
# features_readability_ro.py does the same set_lang("ro") at module load.
textstat.set_lang("ro")

HERE = Path(__file__).resolve().parent
RO_CHAPTER = HERE.parent
BUNDLE = RO_CHAPTER / "h100_payload_ro"
# RO Newsela sources/refs. ro_sources has v0; the full v1..v4 live in splits_with_5v.
RO_ALL = RO_CHAPTER.parent / "newsela_exploration" / "splits_with_5v" / "ro_all"
ART = RO_ALL if RO_ALL.exists() else BUNDLE / "ro_sources"
OUT_DIR = HERE / "outputs"

# Readability axis = FKGL-RO + Gunning Fog + SMOG (computed inline in main, all with
# textstat.set_lang("ro")). The LEMI authors (Chitez et al. 2024) report Gunning Fog
# and SMOG as the closest existing formulas to actual Romanian readability, so these
# are the principled, self-contained, reference-free RO readability axis. We do NOT use
# the real LEMI (formula unreleased/uncalibrated) nor the old z-scored surface composite
# that was mislabelled "LEMI".


# ----------------------------------------------------------------- D-SARI / SARI
# (language-agnostic core, verbatim from h100_payload_v3/score_dsari.py)
def toks(text: str) -> list[str]:
    return text.lower().split()


def ngrams(words: list[str], n: int) -> Counter:
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def sari_components(src, out, ref):
    keeps, dels, adds = [], [], []
    for n in range(1, 5):
        s, c, r = ngrams(src, n), ngrams(out, n), ngrams(ref, n)
        kept = s & c
        kept_good = kept & r
        keepable = s & r
        p1 = sum(kept_good[g] / kept[g] for g in kept_good) / len(kept) if kept else 0.0
        r1 = sum(kept_good[g] / keepable[g] for g in kept_good) / len(keepable) if keepable else 0.0
        keeps.append(2 * p1 * r1 / (p1 + r1) if (p1 + r1) else 0.0)
        deleted = s - c
        del_good = deleted - r
        dels.append(sum(del_good[g] / deleted[g] for g in del_good) / len(deleted) if deleted else 0.0)
        added = set(c) - set(s)
        add_good = added & set(r)
        addable = set(r) - set(s)
        p3 = len(add_good) / len(added) if added else 0.0
        r3 = len(add_good) / len(addable) if addable else 0.0
        adds.append(2 * p3 * r3 / (p3 + r3) if (p3 + r3) else 0.0)
    avg = lambda v: sum(v) / len(v)
    return avg(keeps), avg(dels), avg(adds)


def sent_count(text: str) -> int:
    return max(len([s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]), 1)


def dsari_doc(src_text, out_text, ref_text):
    src, out, ref = toks(src_text), toks(out_text), toks(ref_text)
    f_keep, p_del, f_add = sari_components(src, out, ref)
    i, o, r = len(src), len(out), len(ref)
    o_s, r_s = sent_count(out_text), sent_count(ref_text)
    lp1 = 1.0 if o >= r else math.exp((o - r) / o) if o else 0.0
    lp2 = 1.0 if o <= r else math.exp((r - o) / max(i - r, 1))
    slp = math.exp(-abs(r_s - o_s) / max(r_s, o_s))
    d_keep, d_add, d_del = f_keep * lp2 * slp, f_add * lp1, p_del * lp2
    return {
        "dsari": 100 * (d_keep + d_add + d_del) / 3,
        "sari": 100 * (f_keep + p_del + f_add) / 3,
    }


# ----------------------------------------------------------------- arm labelling
def arm_of(path: str, row: dict) -> str:
    name = Path(path).name
    if "nemotron-ro-newsela" in name:
        return "NEM_newsela"
    if "nemotron-ro-simple-surgical" in name:
        return "NEM_simple_rr"
    if "nemotron-ro-simple-baseline" in name:
        return "NEM_simple"
    if "presurgical" in name:
        return "pre"
    if "gate1_surg" in name:
        return "surg_fprt"
    if "gate0_surg" in name or "surgical-draft_wf0" in name:
        return "surg"
    if "baseline-wfm2" in name:
        return "base_fprt"
    if "baseline-wf0" in name or "simple-baseline" in name:
        return "base"
    return Path(path).stem


# ----------------------------------------------------------------- loaders
def load_arms(arm_args: list[str]) -> dict:
    """{(arm,slug): output_text} from JSONL files/globs/dirs."""
    paths: list[str] = []
    for a in arm_args:
        p = Path(a)
        if p.is_dir():
            paths += [str(x) for x in p.glob("*.jsonl")]
        else:
            paths += glob.glob(a)
    outs = {}
    for f in sorted(set(paths)):
        if f.endswith("_clean.jsonl"):
            continue
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            txt = (rec.get("output_text") or "").strip()
            if txt:
                outs[(arm_of(f, rec), rec["slug"])] = txt
    return outs


def ref_cache(slug: str, refs: list[int], cache: dict):
    if slug not in cache:
        try:
            src = (ART / f"{slug}.ro.0.txt").read_text(encoding="utf-8").strip()
            rs = [(ART / f"{slug}.ro.{v}.txt").read_text(encoding="utf-8").strip() for v in refs]
        except FileNotFoundError:
            cache[slug] = None
            return None
        cache[slug] = (src, rs)
    return cache[slug]


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True,
                    help="JSONL paths / globs / dirs of arm outputs")
    ap.add_argument("--refs", default="2,3", help="RO ref levels, e.g. 2,3")
    ap.add_argument("--smoke", type=int, default=0, help="limit to N slugs")
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for output CSV names")
    args = ap.parse_args()
    refs = [int(v) for v in args.refs.split(",")]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outs = load_arms(args.arms)
    arms = sorted({a for a, _ in outs})
    slugs = sorted({s for _, s in outs})
    if args.smoke:
        slugs = slugs[: args.smoke]
        outs = {(a, s): t for (a, s), t in outs.items() if s in slugs}
    print(f"[suite] arms={arms}  slugs={len(slugs)}  refs={refs}  art={ART}", flush=True)

    cache: dict = {}
    rows = []  # one per (arm, slug)
    for (arm, slug) in sorted(outs):
        if slug not in slugs:
            continue
        rc = ref_cache(slug, refs, cache)
        if rc is None:
            continue
        src, rs = rc
        out_text = outs[(arm, slug)]
        # D-SARI / SARI averaged over refs
        per = [dsari_doc(src, out_text, r) for r in rs]
        dsari = sum(p["dsari"] for p in per) / len(per)
        sari = sum(p["sari"] for p in per) / len(per)
        rows.append({
            "arm": arm, "slug": slug,
            "dsari": dsari, "sari": sari,
            # Readability on grade-like scales, all with RO syllabification
            # (set_lang("ro")). FKGL-RO + Gunning Fog + SMOG: self-contained formulas,
            # no reference corpus, always positive. The LEMI authors (Chitez et al.
            # 2024) report Gunning Fog and SMOG as the closest existing formulas to
            # actual Romanian readability — so these are the principled RO readability
            # axis. (We deliberately do NOT compute the real LEMI: its formula is
            # unreleased/uncalibrated; and we do NOT use the old z-scored surface
            # composite mislabelled "LEMI".)
            "fkgl_ro":     float(textstat.flesch_kincaid_grade(out_text)),
            "gunning_fog": float(textstat.gunning_fog(out_text)),
            "smog":        float(textstat.smog_index(out_text)),
            "out_words": len(out_text.split()),
        })

    # (Readability is computed inline above as FKGL-RO + Gunning Fog + SMOG —
    # self-contained grade-scale formulas, no post-hoc normalization needed.)

    # ---- BERTScore (multilingual) — output vs v0 SOURCE (meaning preservation) ----
    # Mirrors the EN side (score_bertscore_vs_source.py / score_nem_rr_suite.py):
    # BERTScore measures how much of the source meaning the simplification keeps, so
    # the candidate is scored against the v0 source, NOT the references. EN used
    # roberta-large(lang=en); the RO mirror uses bert-base-multilingual-cased via
    # lang="ro" (no comparable RO-only large model — multilingual is the faithful swap).
    if not args.no_bertscore:
        print("[suite] BERTScore vs v0 source (bert-base-multilingual-cased, lang=ro)...",
              flush=True)
        from bert_score import BERTScorer
        scorer = BERTScorer(lang="ro", rescale_with_baseline=False)
        cands, srcs, idx = [], [], []
        for i, r in enumerate(rows):
            src_text = cache[r["slug"]][0]   # v0 source
            cands.append(outs[(r["arm"], r["slug"])])
            srcs.append(src_text)
            idx.append(i)
        P, R, F = scorer.score(cands, srcs, batch_size=64)
        for j, i in enumerate(idx):
            rows[i]["bertscore_f1"] = float(F[j])

    # ---- write ----
    tag = args.tag or "ro_suite"
    out_csv = OUT_DIR / f"{tag}.csv"
    cols = ["arm", "slug", "fkgl_ro", "gunning_fog", "smog", "dsari", "sari"] + \
           (["bertscore_f1"] if not args.no_bertscore else []) + ["out_words"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows([{k: r.get(k) for k in cols} for r in rows])
    print(f"[suite] wrote {out_csv} ({len(rows)} rows)")

    # ---- summary ----
    import pandas as pd
    df = pd.DataFrame(rows)
    metric_cols = [c for c in ["fkgl_ro", "gunning_fog", "smog", "dsari", "sari", "bertscore_f1", "out_words"] if c in df]
    print("\n=== RO metric means per arm (FKGL-RO/Fog/SMOG lower=simpler; D-SARI/SARI/BERT higher=better) ===")
    print(df.groupby("arm")[metric_cols].mean().round(3))
    print(f"\n(n per arm: {df.groupby('arm').size().to_dict()})")


if __name__ == "__main__":
    main()
