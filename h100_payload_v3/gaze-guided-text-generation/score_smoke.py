"""Directional sanity check for gaze-scorer outputs.

Keys rows by (w_fprt, w_rr, entropy_threshold). The baseline is (0,0,0);
every other config is checked against it.

Usage:
    python score_smoke.py stories/output-v3/llama3b-*.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import textstat
import wordfreq

WORD_RE = re.compile(r"[A-Za-z']+")
SENT_RE = re.compile(r"[^.!?]+[.!?]")


def features(text: str) -> dict:
    words = WORD_RE.findall(text)
    if not words:
        return dict(word_len=float("nan"), zipf=float("nan"),
                    sent_len=float("nan"), fkgl=float("nan"), n_words=0)
    lens = [len(w) for w in words]
    zipfs = [wordfreq.zipf_frequency(w.lower(), "en") for w in words]
    sents = SENT_RE.findall(text) or [text]
    sent_lens = [len(WORD_RE.findall(s)) for s in sents if WORD_RE.findall(s)]
    return dict(
        word_len=statistics.mean(lens),
        zipf=statistics.mean(zipfs),
        sent_len=statistics.mean(sent_lens) if sent_lens else float("nan"),
        fkgl=textstat.flesch_kincaid_grade(text),
        n_words=len(words),
    )


def summarize(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return dict(path=path.name, n=0)
    per_doc = [features(r["output_text"]) for r in rows]
    def avg(k):
        vs = [d[k] for d in per_doc if d[k] == d[k]]
        return statistics.mean(vs) if vs else float("nan")
    r0 = rows[0]
    return dict(
        path=path.name,
        w_fprt=r0.get("w_fprt", r0.get("gaze_weight", 0)),
        w_rr=r0.get("w_rr", 0),
        gate=r0.get("entropy_threshold", 0),
        n=len(rows),
        mean_source_words=statistics.mean(r["source_words"] for r in rows),
        mean_output_words=statistics.mean(r["output_words"] for r in rows),
        compression=(statistics.mean(r["output_words"] for r in rows)
                     / max(1, statistics.mean(r["source_words"] for r in rows))),
        word_len=avg("word_len"),
        zipf=avg("zipf"),
        sent_len=avg("sent_len"),
        fkgl=avg("fkgl"),
        mean_elapsed_s=statistics.mean(r.get("elapsed_s", 0) for r in rows),
        mean_gate_rate=statistics.mean(r.get("gate_rate", 0) for r in rows),
    )


def fmt(v):
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    args = p.parse_args()

    summaries = [summarize(Path(x)) for x in args.paths]
    summaries.sort(key=lambda s: (s.get("w_fprt", 0), s.get("w_rr", 0), s.get("gate", 0)))

    cols = ["path", "w_fprt", "w_rr", "gate", "n",
            "mean_source_words", "mean_output_words", "compression",
            "word_len", "zipf", "sent_len", "fkgl",
            "mean_gate_rate", "mean_elapsed_s"]
    widths = {c: max(len(c), max((len(fmt(s.get(c, ""))) for s in summaries), default=1))
              for c in cols}
    print(" | ".join(c.ljust(widths[c]) for c in cols))
    print("-+-".join("-" * widths[c] for c in cols))
    for s in summaries:
        print(" | ".join(fmt(s.get(c, "")).ljust(widths[c]) for c in cols))

    baseline = next((s for s in summaries if s.get("w_fprt") == 0 and s.get("w_rr") == 0), None)
    treated = [s for s in summaries if s is not baseline]
    if baseline and treated:
        print()
        print("Directional check (vs baseline wf=0,wr=0,gate=0):")
        print("  Expected: word_len ↓, zipf ↑, sent_len ↓, fkgl ↓")
        for t in treated:
            checks = {
                "word_len ↓": t["word_len"] < baseline["word_len"],
                "zipf ↑":     t["zipf"]     > baseline["zipf"],
                "sent_len ↓": t["sent_len"] < baseline["sent_len"],
                "fkgl ↓":     t["fkgl"]     < baseline["fkgl"],
            }
            ok = sum(checks.values())
            verdict = "✓ working" if ok >= 3 else ("? ambiguous" if ok == 2 else "✗ wrong direction")
            print(f"  wf={t['w_fprt']:+g} wr={t['w_rr']:+g} gate={t['gate']:g}: {verdict}  "
                  + "  ".join(f"{k}={'Y' if v else 'N'}" for k, v in checks.items()))


if __name__ == "__main__":
    main()
