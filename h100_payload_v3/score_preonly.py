"""Score the variant-E intermediate: RR-surgical applied to the SOURCE, no FPRT step.

Extracts `pre_source_text` from the presurgical (variant E) jsonl and scores it
as a standalone arm `pre_only` — the ablation that isolates what the surgical
pass on raw source contributes before FPRT-gated generation runs.

Metrics here (main venv): FKGL, D-SARI vs v4, BERTScore vs v0 source.
LGBM grade is scored separately by score_preonly_lgbm.py (readerbench venv).

Writes results/preonly_scores.csv and prints comparisons against the existing
base / surg / pre arms.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[1] / "h100_payload_v3")
RES = ROOT / "results"
ART = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
E_JSONL = RES / ("llama3b-presurgical-pre-window1-tf0.2-fk2-ck8-mr0.15-it1"
                 "_phase2_minimal-wfm2-wr0-gate1-beam8.jsonl")
OUT = RES / "preonly_scores.csv"

sys.path.insert(0, str(ROOT))
from score_dsari import dsari_doc  # noqa: E402
from score_fkgl import fkgl  # noqa: E402


def main() -> None:
    recs = [json.loads(l) for l in E_JSONL.read_text().splitlines() if l.strip()]
    print(f"{len(recs)} pre_only texts", file=sys.stderr)

    # --- BERTScore setup (same config as score_bertscore_vs_source.py) ---
    import torch
    from bert_score import BERTScorer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading BERTScorer (roberta-large, device={device})...", file=sys.stderr)
    scorer = BERTScorer(model_type="roberta-large", num_layers=17,
                        lang="en", rescale_with_baseline=False, device=device)

    rows = []
    t0 = time.time()
    BATCH = 8  # long docs; small batches survive MPS better
    for i in range(0, len(recs), BATCH):
        chunk = recs[i:i + BATCH]
        texts = [r["pre_source_text"].strip() for r in chunk]
        srcs = [(ART / f"{r['slug']}.en.0.txt").read_text().strip() for r in chunk]
        v4s = [(ART / f"{r['slug']}.en.4.txt").read_text().strip() for r in chunk]
        with torch.no_grad():
            _, _, F1 = scorer.score(texts, srcs, batch_size=BATCH)
        for r, text, src, v4, f1 in zip(chunk, texts, srcs, v4s, F1.tolist()):
            d = dsari_doc(src, text, v4)
            rows.append({
                "arm": "pre_only", "slug": r["slug"],
                "fkgl": round(fkgl(text), 3),
                "dsari": round(d["dsari"], 3),
                "sari_plain": round(d["sari_plain"], 3),
                "bertscore_src_F1": round(f1, 5),
                "pre_source_words": r["pre_source_words"],
                "source_words": r["source_words"],
            })
        done = i + len(chunk)
        rate = done / (time.time() - t0)
        print(f"  {done}/{len(recs)}  ({rate:.1f}/s)", file=sys.stderr, flush=True)

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}", file=sys.stderr)

    # --- compare against existing arms ---
    import pandas as pd
    from scipy import stats

    po = pd.DataFrame(rows).set_index("slug")
    fk = pd.read_csv(RES / "fkgl.csv").pivot(index="slug", columns="arm", values="fkgl")
    ds = pd.read_csv(RES / "dsari_fixedv4.csv").pivot(index="slug", columns="arm", values="dsari")
    bs = pd.read_csv(RES / "bertscore_vs_source.csv")
    bs["arm"] = bs.config.map(lambda c: "pre" if "pre" in str(c).split("/")[0] else
                              ("surg_fprt" if "gate1_surg" in c else
                               "surg" if "gate0_surg" in c else
                               "base_fprt" if "wfm2" in c else
                               "NEM" if "nemotron" in c else "base"))
    bs = bs[~bs.filename.str.endswith("_clean.jsonl")]
    bsw = bs.pivot(index="slug", columns="arm", values="bertscore_src_F1")

    print("\n=== pre_only (RR-surgical on source, no FPRT) vs existing arms ===")
    print(f"{'metric':<18}{'pre_only':>10}{'v0_src':>10}{'base':>10}{'surg(C)':>10}{'pre(E)':>10}")
    print(f"{'FKGL':<18}{po.fkgl.mean():>10.2f}{fk['v0_source'].mean():>10.2f}"
          f"{fk['base'].mean():>10.2f}{fk['surg'].mean():>10.2f}{fk['pre'].mean():>10.2f}")
    print(f"{'D-SARI (v4)':<18}{po.dsari.mean():>10.2f}{'—':>10}"
          f"{ds['base'].mean():>10.2f}{ds['surg'].mean():>10.2f}{ds['pre'].mean():>10.2f}")
    print(f"{'BERTScore-src':<18}{po.bertscore_src_F1.mean():>10.4f}{'—':>10}"
          f"{bsw['base'].mean():>10.4f}{bsw['surg'].mean():>10.4f}{bsw['pre'].mean():>10.4f}")

    for metric, mine, wide, lower_better in (
            ("FKGL", po.fkgl, fk, True), ("D-SARI", po.dsari, ds, False)):
        for other in ("base", "surg", "pre"):
            d = (mine - wide[other]).dropna()
            p = stats.wilcoxon(d).pvalue
            better = (d < 0).sum() if lower_better else (d > 0).sum()
            print(f"paired {metric:>7} pre_only - {other:>4}: Δ={d.mean():+6.2f}  "
                  f"better on {better}/{len(d)}  p={p:.1e}")


if __name__ == "__main__":
    main()
