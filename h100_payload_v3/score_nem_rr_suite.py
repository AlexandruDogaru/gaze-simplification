"""Full-suite paired scoring for the Nemotron+RR-surgical arm.

Compares nemotron-simple-baseline (draft) vs nemotron-simple-surgical-rr
(output) per article, and also reports each vs the existing heavy-prompt
Nemotron arm for context.

Metrics (the lightweight, dependency-free ones run here):
  FKGL          ref-free readability (pure python)
  word count / % sentences changed (draft->surg)
  D-SARI vs v4  document-level edit match
  SARI vs v4    n-gram edit match
  BERTScore     output vs v0 source (meaning preservation) — needs bert_score

Agg-LENS and LGBM-grade need heavier stacks (BERT_wiki aligner / ReaderBench);
this script prints the commands to run those separately.

Writes results/nem_rr_suite.csv (per-article) and prints paired summary.
"""
from __future__ import annotations

import difflib
import importlib.util
import json
import re
from pathlib import Path

RES = (Path(__file__).resolve().parents[1] / "h100_payload_v3/results")
ART = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")

# reuse FKGL + D-SARI implementations
_fk = importlib.util.spec_from_file_location("fk", RES.parent / "score_fkgl.py")
fk = importlib.util.module_from_spec(_fk); _fk.loader.exec_module(fk)
_ds = importlib.util.spec_from_file_location("ds", RES.parent / "score_dsari.py")
ds = importlib.util.module_from_spec(_ds); _ds.loader.exec_module(ds)


def sents(t):
    t = re.sub(r"\s+", " ", t.strip())
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]


def pct_changed(draft, out):
    a, b = sents(draft), sents(out)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    chg = sum(i2 - i1 for tag, i1, i2, _, _ in sm.get_opcodes() if tag != "equal")
    return 100 * chg / max(len(a), 1)


def main():
    base = {json.loads(l)["slug"]: json.loads(l)
            for l in (RES / "nemotron-simple-baseline.jsonl").read_text().splitlines() if l.strip()}
    surg = {json.loads(l)["slug"]: json.loads(l)
            for l in (RES / "nemotron-simple-surgical-rr.jsonl").read_text().splitlines() if l.strip()}
    slugs = sorted(set(base) & set(surg))
    print(f"{len(slugs)} articles with both draft + surgical\n")

    # BERTScore (output vs v0 source) for draft and surgical
    from bert_score import BERTScorer
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    bs = BERTScorer(model_type="roberta-large", num_layers=17, lang="en",
                    rescale_with_baseline=True, device=dev)

    rows = []
    v0s, drafts, surgs = [], [], []
    for s in slugs:
        try:
            v0 = (ART / f"{s}.en.0.txt").read_text().strip()
            ref4 = (ART / f"{s}.en.4.txt").read_text().strip()
        except FileNotFoundError:
            continue
        d, o = base[s]["output_text"], surg[s]["output_text"]
        dsari_d = ds.dsari_doc(v0, d, ref4)["dsari"]
        dsari_o = ds.dsari_doc(v0, o, ref4)["dsari"]
        rows.append({
            "slug": s,
            "draft_words": len(d.split()), "surg_words": len(o.split()),
            "fkgl_draft": fk.fkgl(d), "fkgl_surg": fk.fkgl(o),
            "dsari_draft": dsari_d, "dsari_surg": dsari_o,
            "pct_changed": pct_changed(d, o),
        })
        v0s.append(v0); drafts.append(d); surgs.append(o)

    # BERTScore vs source, batched
    _, _, f1d = bs.score(drafts, v0s)
    _, _, f1o = bs.score(surgs, v0s)
    for r, bd, bo in zip(rows, f1d.tolist(), f1o.tolist()):
        r["bert_draft"], r["bert_surg"] = bd, bo

    import csv
    with open(RES / "nem_rr_suite.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    import statistics as st
    from scipy import stats as sps
    print("=== PAIRED draft -> surgical (Nemotron + RR-surgical) ===")
    print(f"  n = {len(rows)} articles")
    def paired(key):
        d = [r[f"{key}_surg"] - r[f"{key}_draft"] for r in rows]
        p = sps.wilcoxon(d).pvalue if any(d) else 1.0
        return st.mean(d), p
    print(f"  word Δ          : {st.mean([r['surg_words']-r['draft_words'] for r in rows]):+.1f}")
    print(f"  % sents changed : {st.mean([r['pct_changed'] for r in rows]):.0f}%")
    for k, lab, dirn in [("fkgl", "FKGL", "↓simpler"), ("dsari", "D-SARI", "↑better"),
                         ("bert", "BERTScore-vs-src", "↑more meaning")]:
        m, p = paired(k)
        print(f"  {lab:16} Δ={m:+.3f}  (p={p:.1e})  [{dirn}]")

    print("\n=== Comparison to Llama surg arm (draft->surgical effect) ===")
    print("  Llama surg FKGL Δ ≈ -0.75 (big simplification)")
    print(f"  Nemotron+RR FKGL Δ = {paired('fkgl')[0]:+.3f}  -> {'NULL on simplification (no headroom)' if abs(paired('fkgl')[0])<0.2 else 'non-null'}")
    print("\nStill TODO (heavier stacks): Agg-LENS (needs BERT_wiki aligner) + LGBM grade (needs ReaderBench).")
    print("  -> add nemotron-simple-* to score_agglens.py glob, run in project .venv.")
    print(f"\nwrote {RES/'nem_rr_suite.csv'}")


if __name__ == "__main__":
    main()
