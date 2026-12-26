"""SARI + document-level LENS against the v4 (easiest) Newsela reference.

Companion to score_sari_lens_fixedv2v3.py but: single ref (v4), covers the
Nemotron outputs in the same pass, skips the slow LGBM grade prediction
(grades are reference-free and already in lgbm_grades.csv), and runs LENS
as ONE batched predict call instead of per-article calls.

Writes results/sari_lens_fixedv4.csv
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[1] / "h100_payload_v3")
RES = ROOT / "results"
ART = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
NEM = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron/outputs/generated")
OUT = RES / "sari_lens_fixedv4.csv"
REF_V = 4


def arm_of(name: str) -> str:
    if "nemotron" in name:
        return "NEM"
    if "presurgical" in name:
        return "pre"
    if "gate1_surg" in name:
        return "surg_fprt"
    if "gate0_surg" in name:
        return "surg"
    if "wfm2" in name:
        return "base_fprt"
    return "base"


def main() -> None:
    limit = int(sys.argv[sys.argv.index("--smoke") + 1]) if "--smoke" in sys.argv else None

    outs: dict[tuple[str, str], str] = {}
    for f in sorted(glob.glob(str(RES / "llama3b-*.jsonl"))):
        if f.endswith("_clean.jsonl"):
            continue
        for line in Path(f).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                outs[(arm_of(f), r["slug"])] = r["output_text"]
    for slug in sorted({s for a, s in outs if a == "base"}):
        p = NEM / f"{slug}.en.nemotron.txt"
        if p.exists():
            outs[("NEM", slug)] = p.read_text().strip()

    items = sorted(outs.items())
    if limit:
        per_arm: dict[str, int] = {}
        items = [((a, s), t) for (a, s), t in items
                 if per_arm.setdefault(a, 0) < limit and not per_arm.__setitem__(a, per_arm[a] + 1)]

    src_cache: dict[str, str] = {}
    ref_cache: dict[str, str] = {}
    rows, lens_data = [], []
    for (arm, slug), hyp in items:
        try:
            if slug not in src_cache:
                src_cache[slug] = (ART / f"{slug}.en.0.txt").read_text().strip()
                ref_cache[slug] = (ART / f"{slug}.en.{REF_V}.txt").read_text().strip()
        except FileNotFoundError:
            continue
        rows.append({"arm": arm, "slug": slug, "hyp": hyp})
        lens_data.append({"src": src_cache[slug].lower(), "mt": hyp.lower(),
                          "ref": ref_cache[slug].lower()})
    print(f"{len(rows)} outputs to score vs v{REF_V}", flush=True)

    import evaluate
    sari_metric = evaluate.load("sari")
    for r in rows:
        r["sari"] = float(sari_metric.compute(
            sources=[src_cache[r["slug"]]], predictions=[r["hyp"]],
            references=[[ref_cache[r["slug"]]]])["sari"])
    print("SARI done", flush=True)

    import torch
    from lens import LENS, download_model

    use_mps = torch.backends.mps.is_available()
    model = LENS(download_model("davidheineman/lens"), rescale=True)
    pred = model.model.predict(
        lens_data, batch_size=16,
        devices=[0] if use_mps else None,
        accelerator="mps" if use_mps else "auto",
        num_workers=0, progress_bar=True,
    )
    for r, s in zip(rows, pred.scores):
        r["lens_v4"] = s * 100

    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "slug", "sari_v4", "lens_v4"])
        for r in rows:
            w.writerow([r["arm"], r["slug"], r["sari"], r["lens_v4"]])
    print(f"wrote {OUT}")

    import pandas as pd
    df = pd.DataFrame(rows)
    print(df.groupby("arm")[["sari", "lens_v4"]].mean().round(2).sort_values("lens_v4", ascending=False))


if __name__ == "__main__":
    main()
