"""Sentence-aligned LENS scoring (fixes the 512-token truncation artifact).

Document-level LENS feeds whole articles into a sentence-level metric with a
512-token window, so full-document rewriters (Nemotron, pre) are penalized
for covering source content the encoder never sees.

Here instead, for every OUTPUT sentence we build a sentence-level triple:
    src = most similar v0 source sentence   (content-word F1 alignment)
    mt  = the output sentence
    ref = most similar sentence of the reference (v2 and v3 separately)
and average LENS over sentences and refs -> one score per article.
Every triple fits comfortably in the encoder window.

Usage:
    python3 score_lens_sentence_aligned.py [--smoke N]   # N docs per arm

Writes results/lens_sentence_aligned_v4.csv (per-article rows).
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path

RES = (Path(__file__).resolve().parents[1] / "h100_payload_v3/results")
ART = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
NEM = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron/outputs/generated")
OUT = RES / "lens_sentence_aligned_v4.csv"
REF_VERSIONS = (4,)

STOP = set(
    "the a an and or but of to in on at for with by from as is are was were be been "
    "being it its this that these those he she they we you i his her their our your "
    "not no do does did have has had will would can could may might must shall should "
    "about into over after before between during against more most other some such "
    "only own same so than too very just also then once here there when where why how "
    "all any both each few".split()
)


def sents(text: str) -> list[str]:
    out = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]
    return [s for s in out if len(s.split()) >= 3]


def content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP and len(w) > 2}


def best_match(mt_c: set[str], cand_sets: list[set[str]]) -> int:
    best_i, best_f1 = 0, -1.0
    for i, c in enumerate(cand_sets):
        if not c and not mt_c:
            continue
        inter = len(mt_c & c)
        f1 = 2 * inter / (len(mt_c) + len(c)) if (mt_c or c) else 0.0
        if f1 > best_f1:
            best_i, best_f1 = i, f1
    return best_i


def arm_files() -> list[tuple[str, Path]]:
    files = [(p.name, p) for p in sorted(RES.glob("llama3b-*.jsonl"))
             if not p.name.endswith("_clean.jsonl")]
    return files


def load_outputs(limit: int | None) -> list[tuple[str, str, str]]:
    """-> list of (config_filename, slug, output_text); Nemotron added on base slugs."""
    rows = []
    base_slugs = []
    for name, p in arm_files():
        n = 0
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append((name, r["slug"], r["output_text"]))
            if "baseline-wf0" in name:
                base_slugs.append(r["slug"])
            n += 1
            if limit and n >= limit:
                break
    n = 0
    for slug in base_slugs:
        p = NEM / f"{slug}.en.nemotron.txt"
        if p.exists():
            rows.append(("nemotron-ultra", slug, p.read_text()))
            n += 1
            if limit and n >= limit:
                break
    return rows


def main() -> None:
    limit = None
    if "--smoke" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--smoke") + 1])

    outputs = load_outputs(limit)
    arms = sorted({a for a, _, _ in outputs})
    print(f"{len(outputs)} outputs across {len(arms)} arms", flush=True)

    # cache source/ref sentences + content sets per slug
    src_cache: dict[str, tuple[list[str], list[set[str]]]] = {}
    ref_cache: dict[tuple[str, int], tuple[list[str], list[set[str]]]] = {}

    def get_doc(path: Path):
        ss = sents(path.read_text(encoding="utf-8"))
        return ss, [content(s) for s in ss]

    # build all triples first
    data, meta = [], []  # meta: (arm, slug, n_sents_of_doc) per triple
    skipped = 0
    for arm, slug, out_text in outputs:
        try:
            if slug not in src_cache:
                src_cache[slug] = get_doc(ART / f"{slug}.en.0.txt")
                for v in REF_VERSIONS:
                    ref_cache[(slug, v)] = get_doc(ART / f"{slug}.en.{v}.txt")
        except FileNotFoundError:
            skipped += 1
            continue
        s_sents, s_sets = src_cache[slug]
        mts = sents(out_text)
        for mt in mts:
            mt_c = content(mt)
            src = s_sents[best_match(mt_c, s_sets)]
            for v in REF_VERSIONS:
                r_sents, r_sets = ref_cache[(slug, v)]
                ref = r_sents[best_match(mt_c, r_sets)]
                data.append({"src": src.lower(), "mt": mt.lower(), "ref": ref.lower()})
                meta.append((arm, slug))
    print(f"{len(data)} sentence triples ({skipped} docs skipped)", flush=True)

    import torch
    from lens import LENS, download_model

    use_mps = torch.backends.mps.is_available()
    ckpt = download_model("davidheineman/lens")
    model = LENS(ckpt, rescale=True)
    t0 = time.time()
    pred = model.model.predict(
        data, batch_size=32,
        devices=[0] if use_mps else None,
        accelerator="mps" if use_mps else "auto",
        num_workers=0, progress_bar=True,
    )
    scores = [s * 100 for s in pred.scores]
    print(f"predict done in {time.time()-t0:.0f}s", flush=True)

    # aggregate per (arm, slug)
    agg: dict[tuple[str, str], list[float]] = {}
    for (arm, slug), sc in zip(meta, scores):
        agg.setdefault((arm, slug), []).append(sc)

    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "slug", "lens_sent_mean", "n_triples"])
        for (arm, slug), vals in sorted(agg.items()):
            w.writerow([arm, slug, sum(vals) / len(vals), len(vals)])
    print(f"wrote {OUT}")

    # compact per-arm summary
    by_arm: dict[str, list[float]] = {}
    for (arm, slug), vals in agg.items():
        by_arm.setdefault(arm, []).append(sum(vals) / len(vals))
    print(f"\n{'arm':<70} {'n':>4} {'LENS-sent':>9}")
    for arm, vals in sorted(by_arm.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        print(f"{arm:<70} {len(vals):>4} {sum(vals)/len(vals):>9.2f}")


if __name__ == "__main__":
    main()
