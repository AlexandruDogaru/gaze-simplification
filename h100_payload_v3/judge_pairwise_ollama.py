"""Blind pairwise LLM-judge evaluation via Ollama (local daemon, cloud models OK).

Comparisons (each over the 200 v3 slugs, both A/B orderings):
  surg_vs_base : RR-surgical output vs plain Llama-3B baseline output
  nem_vs_base  : Nemotron-Ultra output vs plain Llama-3B baseline output

The judge sees the source article and two anonymized rewrites, and gives
per-criterion verdicts (meaning preservation, fluency, overall suitability
for a 7-9 year old reader) as constrained JSON.

Usage:
  python3 judge_pairwise_ollama.py --model gpt-oss:120b-cloud [--smoke N] [--workers 4]
  python3 judge_pairwise_ollama.py --summarize    # aggregate existing results

Results append to results/llm_judge_pairwise.jsonl (resumable; finished
(comparison, slug, order) triples are skipped on rerun).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[1] / "h100_payload_v3")
RES = ROOT / "results"
ART = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
NEM = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron/outputs/generated")
# --normalize-ws: collapse all whitespace in source and both candidates, so the
# judge cannot reward paragraph formatting (the surgical splicer strips newlines —
# a harness artifact, not a property of the method). Writes to a separate file.
NORM_WS = "--normalize-ws" in __import__("sys").argv
OUT = RES / ("llm_judge_pairwise_normws.jsonl" if NORM_WS else "llm_judge_pairwise.jsonl")
OLLAMA_URL = "http://localhost:11434/api/chat"


def norm(text: str) -> str:
    import re as _re
    return _re.sub(r"\s+", " ", text).strip() if NORM_WS else text

SCHEMA = {
    "type": "object",
    "properties": {
        "meaning": {"type": "string", "enum": ["A", "B", "tie"]},
        "fluency": {"type": "string", "enum": ["A", "B", "tie"]},
        "overall": {"type": "string", "enum": ["A", "B", "tie"]},
        "reason": {"type": "string"},
    },
    "required": ["meaning", "fluency", "overall", "reason"],
}

PROMPT = """\
You are an expert evaluator of text simplification. Below is a news article \
(SOURCE) and two rewrites of it (TEXT A and TEXT B), both written for a child \
reader aged 7-9.

Compare the two rewrites on three criteria, judged independently:
1. meaning: which rewrite preserves the source's important facts more faithfully \
(no invented facts, no critical omissions, no distortions)?
2. fluency: which rewrite is better written — coherent, natural, well-organized \
prose with no repetition loops, truncation, or awkward phrasing?
3. overall: which is the better simplification FOR A 7-9 YEAR OLD overall, \
weighing faithfulness, readability, and age-appropriateness?

Use "tie" only when the two are genuinely indistinguishable on that criterion. \
Do not reward a rewrite merely for being longer or for copying the source.

SOURCE:
\"\"\"{src}\"\"\"

TEXT A:
\"\"\"{a}\"\"\"

TEXT B:
\"\"\"{b}\"\"\"

Answer with JSON only: {{"meaning": "A|B|tie", "fluency": "A|B|tie", \
"overall": "A|B|tie", "reason": "<one short sentence>"}}"""


def load_outputs() -> dict[str, dict[str, str]]:
    """-> {arm: {slug: text}} for base, surg, nem."""
    arms: dict[str, dict[str, str]] = {"base": {}, "surg": {}, "nem": {}}
    for line in (RES / "llama3b-simple-baseline-wf0-wr0-gate0-beam8.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            arms["base"][r["slug"]] = r["output_text"]
    surg_file = glob.glob(str(RES / "llama3b-simple-surgical-draft_wf0*gate0_surg*.jsonl"))[0]
    for line in Path(surg_file).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            arms["surg"][r["slug"]] = r["output_text"]
    for slug in arms["base"]:
        p = NEM / f"{slug}.en.nemotron.txt"
        if p.exists():
            arms["nem"][slug] = p.read_text().strip()
    return arms


def call_judge(model: str, src: str, a: str, b: str, timeout: int = 600) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(src=src, a=a, b=b)}],
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0},
    }
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode())
    content = (raw.get("message", {}).get("content") or "").strip()
    # some cloud models ignore the format constraint and wrap JSON in ``` fences
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON object in judge reply: {content[:200]!r}")
    verdict = json.loads(m.group(0))
    for k in ("meaning", "fluency", "overall"):
        if verdict.get(k) not in ("A", "B", "tie"):
            raise ValueError(f"bad verdict field {k}={verdict.get(k)!r}")
    verdict["_eval_count"] = raw.get("eval_count")
    return verdict


def summarize() -> None:
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    print(f"{len(rows)} judgments in {OUT.name}")
    for comp in sorted({r["comparison"] for r in rows}):
        sub = [r for r in rows if r["comparison"] == comp]
        sys_name = comp.split("_vs_")[0]
        print(f"\n=== {comp} (n={len(sub)} judgments, {len({r['slug'] for r in sub})} slugs) ===")
        for crit in ("meaning", "fluency", "overall"):
            wins = sum(1 for r in sub if r["winner_" + crit] == sys_name)
            loss = sum(1 for r in sub if r["winner_" + crit] == "base")
            tie = sum(1 for r in sub if r["winner_" + crit] == "tie")
            n = wins + loss
            if n:
                from scipy import stats as st
                p = st.binomtest(wins, n).pvalue
                print(f"  {crit:8} {sys_name} {wins:3} | base {loss:3} | tie {tie:3}   "
                      f"win-rate(excl. ties)={wins/n:.2f}  sign-test p={p:.2e}")
        # per-slug consistency across the two orderings
        by_slug: dict[str, list] = {}
        for r in sub:
            by_slug.setdefault(r["slug"], []).append(r["winner_overall"])
        both = [v for v in by_slug.values() if len(v) == 2]
        agree = sum(1 for v in both if v[0] == v[1])
        if both:
            print(f"  ordering consistency (overall): {agree}/{len(both)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-oss:120b-cloud")
    ap.add_argument("--smoke", type=int, default=0, help="limit to N slugs per comparison")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--normalize-ws", action="store_true")
    args = ap.parse_args()

    if args.summarize:
        summarize()
        return

    arms = load_outputs()
    slugs = sorted(arms["base"])
    if args.smoke:
        slugs = slugs[: args.smoke]

    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["comparison"], r["slug"], r["order"]))

    src_cache = {s: (ART / f"{s}.en.0.txt").read_text().strip() for s in slugs}

    tasks = []
    for comp, sys_arm in (("surg_vs_base", "surg"), ("nem_vs_base", "nem")):
        for slug in slugs:
            if slug not in arms[sys_arm]:
                continue
            for order in ("sys_first", "base_first"):
                if (comp, slug, order) not in done:
                    tasks.append((comp, sys_arm, slug, order))
    print(f"{len(tasks)} judgments to run ({len(done)} already done), model={args.model}", flush=True)

    lock = threading.Lock()
    n_done = n_err = 0
    t0 = time.time()

    def run(task):
        comp, sys_arm, slug, order = task
        sys_text, base_text = norm(arms[sys_arm][slug]), norm(arms["base"][slug])
        a, b = (sys_text, base_text) if order == "sys_first" else (base_text, sys_text)
        v = call_judge(args.model, norm(src_cache[slug]), a, b)
        label = {"A": sys_arm if order == "sys_first" else "base",
                 "B": "base" if order == "sys_first" else sys_arm,
                 "tie": "tie"}
        return {
            "comparison": comp, "slug": slug, "order": order, "model": args.model,
            "winner_meaning": label[v["meaning"]],
            "winner_fluency": label[v["fluency"]],
            "winner_overall": label[v["overall"]],
            "reason": v.get("reason", ""),
        }

    with open(OUT, "a") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run, t): t for t in tasks}
        for fut in as_completed(futs):
            with lock:
                try:
                    row = fut.result()
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    n_done += 1
                except Exception as e:
                    n_err += 1
                    print(f"  ERROR {futs[fut][:3]}: {e!r}", file=sys.stderr, flush=True)
                if (n_done + n_err) % 25 == 0:
                    rate = n_done / max(time.time() - t0, 1)
                    print(f"  {n_done} ok / {n_err} err  ({rate:.2f}/s, "
                          f"~{(len(tasks)-n_done-n_err)/max(rate,1e-9)/60:.0f} min left)", flush=True)

    print(f"done: {n_done} ok, {n_err} errors in {(time.time()-t0)/60:.1f} min")
    summarize()


if __name__ == "__main__":
    main()
