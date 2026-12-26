"""FKGL (Flesch-Kincaid Grade Level) per output for all arms + Nemotron + v0 source.

FKGL = 0.39 * (words/sentences) + 11.8 * (syllables/word) - 15.59
Syllables via the standard vowel-group heuristic (consistent across arms,
so paired comparisons are unaffected by heuristic error).

Writes results/fkgl.csv
"""
from __future__ import annotations

import csv
import glob
import json
import re
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[1] / "h100_payload_v3")
RES = ROOT / "results"
ART = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
NEM = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron/outputs/generated")
OUT = RES / "fkgl.csv"

VOWELS = "aeiouy"


def syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    n, prev = 0, False
    for ch in w:
        isv = ch in VOWELS
        if isv and not prev:
            n += 1
        prev = isv
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
        n -= 1
    return max(n, 1)


def fkgl(text: str) -> float:
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]
    words = re.findall(r"[A-Za-z']+", text)
    if not sents or not words:
        return float("nan")
    syl = sum(syllables(w) for w in words)
    return 0.39 * len(words) / len(sents) + 11.8 * syl / len(words) - 15.59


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
    outs: dict[tuple[str, str], str] = {}
    for f in glob.glob(str(RES / "llama3b-*.jsonl")):
        if f.endswith("_clean.jsonl"):
            continue
        for line in Path(f).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                outs[(arm_of(f), r["slug"])] = r["output_text"]
    slugs = sorted({s for a, s in outs if a == "base"})
    for slug in slugs:
        p = NEM / f"{slug}.en.nemotron.txt"
        if p.exists():
            outs[("NEM", slug)] = p.read_text().strip()
        try:
            outs[("v0_source", slug)] = (ART / f"{slug}.en.0.txt").read_text().strip()
        except FileNotFoundError:
            pass

    rows = [{"arm": a, "slug": s, "fkgl": round(fkgl(t), 3)} for (a, s), t in sorted(outs.items())]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "slug", "fkgl"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")

    import pandas as pd
    from scipy import stats

    df = pd.DataFrame(rows)
    print(df.groupby("arm").fkgl.mean().round(2).sort_values())
    wide = df.pivot(index="slug", columns="arm", values="fkgl")
    for a in ("surg", "NEM", "base_fprt", "surg_fprt", "pre"):
        d = (wide[a] - wide["base"]).dropna()
        print(f"paired {a:>9} - base: Δ={d.mean():+5.2f}  simpler on {(d < 0).sum()}/{len(d)}  "
              f"p={stats.wilcoxon(d).pvalue:.1e}")


if __name__ == "__main__":
    main()
