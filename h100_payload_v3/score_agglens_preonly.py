"""Agg-LENS vs v4 for the pre_only arm (RR-surgical on source, no FPRT step).

Same pipeline as score_agglens.py (whose Aligner/graph/LENS code is imported),
but the simplification S is `pre_source_text` from the variant-E jsonl.

Usage: python3 score_agglens_preonly.py   (refs fixed to v4)
Writes results/agglens_preonly_v4.csv, checkpoint results/agglens_preonly_triples_v4.jsonl
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = (Path(__file__).resolve().parents[1] / "h100_payload_v3")
sys.path.insert(0, str(ROOT))
from score_agglens import Aligner, components, sent_tokenize, DEVICE  # noqa: E402

RES = ROOT / "results"
ART = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
E_JSONL = RES / ("llama3b-presurgical-pre-window1-tf0.2-fk2-ck8-mr0.15-it1"
                 "_phase2_minimal-wfm2-wr0-gate1-beam8.jsonl")
REF_V = 4
OUT = RES / "agglens_preonly_v4.csv"
CKPT = RES / "agglens_preonly_triples_v4.jsonl"


def main() -> None:
    texts = {r["slug"]: r["pre_source_text"].strip()
             for r in (json.loads(l) for l in E_JSONL.read_text().splitlines() if l.strip())}
    slugs = sorted(texts)

    all_triples: list[dict] = []
    done_slugs: set[str] = set()
    if CKPT.exists():
        for line in CKPT.read_text().splitlines():
            if line.strip():
                t = json.loads(line)
                all_triples.append(t)
                done_slugs.add(t["slug"])
        print(f"resuming: {len(done_slugs)} slugs aligned ({len(all_triples)} components)", flush=True)

    aligner = Aligner() if len(done_slugs) < len(slugs) else None
    t0 = time.time()
    with open(CKPT, "a") as ckpt_f:
        for k, slug in enumerate(slugs, 1):
            if slug in done_slugs:
                continue
            try:
                c_text = (ART / f"{slug}.en.0.txt").read_text().strip().replace("\n", " ")
                r_text = (ART / f"{slug}.en.{REF_V}.txt").read_text().strip().replace("\n", " ")
            except FileNotFoundError:
                continue
            csents = sent_tokenize(c_text)
            rsents = sent_tokenize(r_text)
            ssents = sent_tokenize(texts[slug].replace("\n", " "))
            cr = aligner.matrix(csents, rsents)
            cs = aligner.matrix(csents, ssents)
            slug_triples = [{"arm": "pre_only", "slug": slug, "ref_v": REF_V,
                             "src": s.lower(), "mt": m.lower(), "ref": r.lower()}
                            for s, m, r in components(csents, ssents, rsents, cs, cr)]
            for t in slug_triples:
                ckpt_f.write(json.dumps(t) + "\n")
            ckpt_f.flush()
            all_triples.extend(slug_triples)
            if DEVICE == "mps":
                torch.mps.empty_cache()
            print(f"  aligned {k}/{len(slugs)} {slug} ({time.time()-t0:.0f}s, "
                  f"{len(all_triples)} components)", flush=True)

    print(f"alignment done: {len(all_triples)} components", flush=True)

    from lens import LENS, download_model
    model = LENS(download_model("davidheineman/lens"), rescale=True)
    pred = model.model.predict(
        [{"src": t["src"], "mt": t["mt"], "ref": t["ref"]} for t in all_triples],
        batch_size=32, devices=[0] if DEVICE == "mps" else None,
        accelerator="mps" if DEVICE == "mps" else "auto",
        num_workers=0, progress_bar=True,
    )
    for t, s in zip(all_triples, pred.scores):
        t["score"] = s * 100

    agg: dict[str, list[float]] = {}
    for t in all_triples:
        agg.setdefault(t["slug"], []).append(t["score"])
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "slug", "agglens", f"agglens_v{REF_V}", f"ncomp_v{REF_V}"])
        for slug, scores in sorted(agg.items()):
            m = sum(scores) / len(scores)
            w.writerow(["pre_only", slug, m, m, len(scores)])
    print(f"wrote {OUT}")

    import pandas as pd
    from scipy import stats
    po = pd.read_csv(OUT).set_index("slug")["agglens"]
    other = pd.read_csv(RES / "agglens_fixedv4.csv").pivot(index="slug", columns="arm", values="agglens")
    print(f"\npre_only Agg-LENS(v4) mean = {po.mean():.2f}")
    for a in ("base", "surg", "pre", "NEM"):
        d = (po - other[a]).dropna()
        print(f"paired pre_only - {a:>4}: Δ={d.mean():+6.2f}  wins={(d > 0).sum()}/{len(d)}  "
              f"p={stats.wilcoxon(d).pvalue:.1e}")


if __name__ == "__main__":
    main()
