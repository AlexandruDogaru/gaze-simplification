"""Romanian preference pairwise judging (the judge's own opinion of quality).

Romanian mirror of h100_payload_v3/judge_pairwise_ollama.py. The judge sees the
RO source and two rewrites and picks the better simplification for a 7-9 year
old on meaning / fluency / overall. Prompt in Romanian; both orderings;
candidates whitespace-normalized so the surgical splicer's stripped paragraph
breaks cannot bias the verdict.

Same caveat as English: GLM is not externally validated as a simplification
judge. Use judge_closeness_ro.py --validate for the sanity check.

Usage:
  python3 judge_preference_ro.py --model glm-5.1:cloud [--smoke N] [--workers 4]
  python3 judge_preference_ro.py --summarize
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

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "newsela_exploration/splits_with_5v/ro_all"
GEN = REPO / "ro_chapter/h100_payload_ro/results"
OUTDIR = REPO / "ro_chapter/eval_ro/outputs"
OUT = OUTDIR / "llm_judge_preference_ro.jsonl"
OLLAMA_URL = "http://localhost:11434/api/chat"

BASE_FILE = "llama3b-simple-baseline-wf0-wr0-gate0-beam4.jsonl"
SURG_GLOB = "llama3b-simple-surgical-draft_wf0-wr0-gate0_surg*beam4.jsonl"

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
Ești un evaluator expert al simplificării de text. Mai jos se află un articol \
de știri (SURSA) și două rescrieri ale lui (TEXT A și TEXT B), ambele scrise \
pentru un cititor copil de 7-9 ani.

Compară cele două rescrieri după trei criterii, judecate independent:
1. sens (meaning): care rescriere păstrează mai fidel faptele importante din \
sursă (fără fapte inventate, fără omisiuni critice, fără distorsiuni)?
2. fluență (fluency): care rescriere este mai bine scrisă — coerentă, naturală, \
bine organizată, fără bucle de repetiție, trunchieri sau formulări stângace?
3. ansamblu (overall): care este, în ansamblu, simplificarea mai bună PENTRU UN \
COPIL DE 7-9 ANI, cântărind fidelitatea, lizibilitatea și potrivirea pentru \
vârstă?

Folosește "tie" doar când cele două sunt cu adevărat imposibil de diferențiat pe \
acel criteriu. Nu răsplăti o rescriere doar pentru că este mai lungă sau pentru \
că copiază sursa.

SURSA:
\"\"\"{src}\"\"\"

TEXT A:
\"\"\"{a}\"\"\"

TEXT B:
\"\"\"{b}\"\"\"

Răspunde DOAR cu JSON: {{"meaning": "A|B|tie", "fluency": "A|B|tie", "overall": "A|B|tie", "reason": "<o singură propoziție scurtă>"}}"""


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def call_judge(model, src, a, b, timeout=600) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(src=src, a=a, b=b)}],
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
    for k in ("meaning", "fluency", "overall"):
        if v.get(k) not in ("A", "B", "tie"):
            raise ValueError(f"bad {k}={v.get(k)!r}")
    return v


def load_jsonl(path: str) -> dict[str, str]:
    return {json.loads(l)["slug"]: norm(json.loads(l)["output_text"])
            for l in Path(path).read_text().splitlines() if l.strip()}


def summarize() -> None:
    from scipy import stats
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    print(f"{len(rows)} preference judgments over {len({r['slug'] for r in rows})} slugs")
    for crit in ("meaning", "fluency", "overall"):
        surg = sum(1 for r in rows if r[f"winner_{crit}"] == "surg")
        base = sum(1 for r in rows if r[f"winner_{crit}"] == "base")
        tie = sum(1 for r in rows if r[f"winner_{crit}"] == "tie")
        n = surg + base
        p = stats.binomtest(surg, n).pvalue if n else 1.0
        print(f"  {crit:8s}: surg {surg} | base {base} | tie {tie}   "
              f"surg-rate {surg/n:.2f} (p={p:.2e})" if n else f"  {crit}: all ties")
    by = {}
    for r in rows:
        by.setdefault(r["slug"], []).append(r["winner_overall"])
    both = [v for v in by.values() if len(v) == 2]
    print(f"  ordering consistency (overall): {sum(1 for v in both if v[0]==v[1])}/{len(both)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="glm-5.1:cloud")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(); return

    base = load_jsonl(str(GEN / BASE_FILE))
    surg = load_jsonl(glob.glob(str(GEN / SURG_GLOB))[0])
    slugs = sorted(set(base) & set(surg))
    if args.smoke:
        slugs = slugs[: args.smoke]
    src, keep = {}, []
    for s in slugs:
        try:
            src[s] = norm((ART / f"{s}.ro.0.txt").read_text())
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
        a, b = (surg[slug], base[slug]) if order == "surg_first" else (base[slug], surg[slug])
        v = call_judge(args.model, src[slug], a, b)
        label = {"A": "surg" if order == "surg_first" else "base",
                 "B": "base" if order == "surg_first" else "surg", "tie": "tie"}
        return {"slug": slug, "order": order, "model": args.model,
                "winner_meaning": label[v["meaning"]],
                "winner_fluency": label[v["fluency"]],
                "winner_overall": label[v["overall"]],
                "reason": v.get("reason", "")}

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
                    print(f"  {nok} ok / {nerr} err ({rate:.2f}/s)", flush=True)

    print(f"done: {nok} ok, {nerr} err in {(time.time()-t0)/60:.1f} min")
    summarize()


if __name__ == "__main__":
    main()
