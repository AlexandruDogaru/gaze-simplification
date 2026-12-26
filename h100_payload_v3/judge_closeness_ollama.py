"""Reference-grounded pairwise judging: which system output is CLOSER to the
human Newsela simplification?

Unlike judge_pairwise_ollama.py (which asks the judge for its own opinion of
quality — leaking the judge's adult-fluency taste), this grounds the judgment
in the human gold standard: the judge sees the source + the human Newsela v3
and v4 simplifications, and decides which of two system outputs (A/B) is closer
to how the human editors actually simplified — in content kept/cut, simplicity,
and style. This removes the judge's personal taste and tests the real claim:
"RR-surgical produces simplifications more like a human expert's."

Comparison: surg vs base (both orderings, whitespace-normalized).

Usage:
  python3 judge_closeness_ollama.py --model glm-5.1:cloud [--smoke N] [--workers 4]
  python3 judge_closeness_ollama.py --summarize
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
OUT = RES / "llm_judge_closeness.jsonl"
OLLAMA_URL = "http://localhost:11434/api/chat"

SCHEMA = {
    "type": "object",
    "properties": {
        "closer": {"type": "string", "enum": ["A", "B", "tie"]},
        "reason": {"type": "string"},
    },
    "required": ["closer", "reason"],
}

PROMPT = """\
You are evaluating text simplification against a human gold standard.

Below is a news article (SOURCE), then TWO human expert simplifications of it \
written by professional Newsela editors for child readers (HUMAN-SIMPLER and \
HUMAN-SIMPLEST — these show the acceptable range of how a human simplifies this \
article: what they keep vs. cut, how short they make sentences, and their \
style). Then two automatic system attempts: TEXT A and TEXT B.

Your task: decide which system attempt — A or B — is CLOSER to the human \
simplifications overall. Judge closeness in: (1) which facts/details were kept \
vs. cut, (2) how simple and short the sentences are, (3) the overall reading \
style for a child. The human references are the target; an output that matches \
how the humans simplified is better, even if it is shorter, plainer, or drops \
detail — that is what human simplification does. Do not prefer an output just \
for being longer, smoother for an adult, or closer to the original SOURCE.

SOURCE:
\"\"\"{src}\"\"\"

HUMAN-SIMPLER (Newsela):
\"\"\"{ref_mid}\"\"\"

HUMAN-SIMPLEST (Newsela):
\"\"\"{ref_easy}\"\"\"

TEXT A:
\"\"\"{a}\"\"\"

TEXT B:
\"\"\"{b}\"\"\"

Answer with JSON only: {{"closer": "A|B|tie", "reason": "<one short sentence>"}}"""


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def call_judge(model: str, src, ref_mid, ref_easy, a, b, timeout: int = 600) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(
            src=src, ref_mid=ref_mid, ref_easy=ref_easy, a=a, b=b)}],
        "stream": False, "format": SCHEMA, "options": {"temperature": 0},
    }
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode())
    content = (raw.get("message", {}).get("content") or "").strip()
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON in reply: {content[:200]!r}")
    v = json.loads(m.group(0))
    if v.get("closer") not in ("A", "B", "tie"):
        raise ValueError(f"bad closer={v.get('closer')!r}")
    return v


def load_arm(pattern: str) -> dict[str, str]:
    f = glob.glob(str(RES / pattern))[0]
    return {json.loads(l)["slug"]: norm(json.loads(l)["output_text"])
            for l in Path(f).read_text().splitlines() if l.strip()}


def summarize() -> None:
    from scipy import stats
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    print(f"{len(rows)} closeness judgments over {len({r['slug'] for r in rows})} slugs")
    surg = sum(1 for r in rows if r["winner"] == "surg")
    base = sum(1 for r in rows if r["winner"] == "base")
    tie = sum(1 for r in rows if r["winner"] == "tie")
    n = surg + base
    print(f"  closer-to-human:  surg {surg} | base {base} | tie {tie}")
    if n:
        print(f"  surg win-rate (excl. ties) = {surg/n:.2f}   sign-test p={stats.binomtest(surg, n).pvalue:.2e}")
    by = {}
    for r in rows:
        by.setdefault(r["slug"], []).append(r["winner"])
    both = [v for v in by.values() if len(v) == 2]
    print(f"  ordering consistency: {sum(1 for v in both if v[0]==v[1])}/{len(both)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="glm-5.1:cloud")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(); return

    base = load_arm("llama3b-simple-baseline-wf0-wr0-gate0-beam8.jsonl")
    surg = load_arm("llama3b-simple-surgical-draft_wf0*gate0_surg*.jsonl")
    slugs = sorted(set(base) & set(surg))
    if args.smoke:
        slugs = slugs[: args.smoke]

    src = {}
    refs = {}
    keep = []
    for s in slugs:
        try:
            src[s] = norm((ART / f"{s}.en.0.txt").read_text())
            refs[s] = (norm((ART / f"{s}.en.3.txt").read_text()),
                       norm((ART / f"{s}.en.4.txt").read_text()))
            keep.append(s)
        except FileNotFoundError:
            continue
    slugs = keep

    done = set()
    if OUT.exists():
        for l in OUT.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done.add((r["slug"], r["order"]))
    tasks = [(s, o) for s in slugs for o in ("surg_first", "base_first")
             if (s, o) not in done]
    print(f"{len(tasks)} judgments to run ({len(done)} done), model={args.model}", flush=True)

    lock = threading.Lock()
    nok = nerr = 0
    t0 = time.time()

    def run(task):
        slug, order = task
        ref_mid, ref_easy = refs[slug]
        a, b = (surg[slug], base[slug]) if order == "surg_first" else (base[slug], surg[slug])
        v = call_judge(args.model, src[slug], ref_mid, ref_easy, a, b)
        lab = {"A": "surg" if order == "surg_first" else "base",
               "B": "base" if order == "surg_first" else "surg", "tie": "tie"}
        return {"slug": slug, "order": order, "model": args.model,
                "winner": lab[v["closer"]], "reason": v.get("reason", "")}

    with open(OUT, "a") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run, t): t for t in tasks}
        for fut in as_completed(futs):
            with lock:
                try:
                    f.write(json.dumps(fut.result()) + "\n"); f.flush(); nok += 1
                except Exception as e:
                    nerr += 1
                    print(f"  ERR {futs[fut]}: {e!r}", file=sys.stderr, flush=True)
                if (nok + nerr) % 25 == 0:
                    rate = nok / max(time.time() - t0, 1)
                    print(f"  {nok} ok / {nerr} err ({rate:.2f}/s, "
                          f"~{(len(tasks)-nok-nerr)/max(rate,1e-9)/60:.0f} min left)", flush=True)

    print(f"done: {nok} ok, {nerr} err in {(time.time()-t0)/60:.1f} min")
    summarize()


if __name__ == "__main__":
    main()
