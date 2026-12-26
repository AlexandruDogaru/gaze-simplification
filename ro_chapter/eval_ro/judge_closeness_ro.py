"""Romanian reference-grounded pairwise judging: which system output is CLOSER
to the human (translated-Newsela) simplification?

Romanian mirror of h100_payload_v3/judge_closeness_ollama.py. The judge sees the
RO source + the RO Newsela v3/v4 simplifications and decides which of two system
outputs is closer to how the human editors simplified. Prompt is in Romanian so
the judge reads and reasons in-language.

Caveat (same as English): there is no external validation that GLM is a reliable
simplification judge. We sanity-check it on an unambiguous pair (Nemotron-Newsela
vs the 3B baseline) before trusting it on the close C-vs-A comparison; pass
--validate to run that check.

Usage:
  python3 judge_closeness_ro.py --model glm-5.1:cloud [--smoke N] [--workers 4]
  python3 judge_closeness_ro.py --validate          # NEM vs base sanity pair
  python3 judge_closeness_ro.py --summarize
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
NEM = REPO / "ro_chapter/nemotron_ro/outputs"
OUTDIR = REPO / "ro_chapter/eval_ro/outputs"
OUT = OUTDIR / "llm_judge_closeness_ro.jsonl"
OUT_VAL = OUTDIR / "llm_judge_closeness_ro_validate.jsonl"
OLLAMA_URL = "http://localhost:11434/api/chat"

BASE_FILE = "llama3b-simple-baseline-wf0-wr0-gate0-beam4.jsonl"
SURG_GLOB = "llama3b-simple-surgical-draft_wf0-wr0-gate0_surg*beam4.jsonl"

SCHEMA = {
    "type": "object",
    "properties": {
        "closer": {"type": "string", "enum": ["A", "B", "tie"]},
        "reason": {"type": "string"},
    },
    "required": ["closer", "reason"],
}

PROMPT = """\
Evaluezi simplificarea automată a unui text în raport cu un standard uman.

Mai jos se află un articol de știri (SURSA), apoi DOUĂ simplificări scrise de \
editori umani profesioniști (Newsela) pentru cititori copii (UMAN-SIMPLU și \
UMAN-CEL-MAI-SIMPLU — acestea arată intervalul acceptabil al modului în care un \
om simplifică acest articol: ce păstrează vs. ce taie, cât de scurte face \
propozițiile și stilul). Apoi două încercări automate: TEXT A și TEXT B.

Sarcina ta: decide care încercare automată — A sau B — este MAI APROAPE de \
simplificările umane în ansamblu. Judecă apropierea după: (1) ce fapte/detalii \
au fost păstrate vs. tăiate, (2) cât de simple și scurte sunt propozițiile, (3) \
stilul general de citire pentru un copil. Referințele umane sunt ținta; un text \
care se potrivește cu felul în care au simplificat oamenii este mai bun, chiar \
dacă este mai scurt, mai simplu sau pierde detalii — asta face simplificarea \
umană. Nu prefera un text doar pentru că este mai lung, mai fluent pentru un \
adult sau mai apropiat de SURSĂ.

SURSA:
\"\"\"{src}\"\"\"

UMAN-SIMPLU (Newsela):
\"\"\"{ref_mid}\"\"\"

UMAN-CEL-MAI-SIMPLU (Newsela):
\"\"\"{ref_easy}\"\"\"

TEXT A:
\"\"\"{a}\"\"\"

TEXT B:
\"\"\"{b}\"\"\"

Răspunde DOAR cu JSON: {{"closer": "A|B|tie", "reason": "<o singură propoziție scurtă>"}}"""


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def call_judge(model, src, ref_mid, ref_easy, a, b, timeout=600) -> dict:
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


def load_jsonl(path: str) -> dict[str, str]:
    return {json.loads(l)["slug"]: norm(json.loads(l)["output_text"])
            for l in Path(path).read_text().splitlines() if l.strip()}


def load_nem(stem: str) -> dict[str, str]:
    """Nemotron RO outputs are sharded; merge all shards + the base file."""
    out: dict[str, str] = {}
    for f in sorted(glob.glob(str(NEM / f"{stem}*.jsonl"))):
        for l in Path(f).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                out[r["slug"]] = norm(r.get("output_text") or r.get("text", ""))
    return out


def summarize(path: Path, sys_name: str) -> None:
    from scipy import stats
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    print(f"{len(rows)} closeness judgments over {len({r['slug'] for r in rows})} slugs ({path.name})")
    win = sum(1 for r in rows if r["winner"] == sys_name)
    base = sum(1 for r in rows if r["winner"] == "base")
    tie = sum(1 for r in rows if r["winner"] == "tie")
    n = win + base
    print(f"  closer-to-human:  {sys_name} {win} | base {base} | tie {tie}")
    if n:
        print(f"  {sys_name} win-rate (excl. ties) = {win/n:.2f}   "
              f"sign-test p={stats.binomtest(win, n).pvalue:.2e}")
    by = {}
    for r in rows:
        by.setdefault(r["slug"], []).append(r["winner"])
    both = [v for v in by.values() if len(v) == 2]
    print(f"  ordering consistency: {sum(1 for v in both if v[0]==v[1])}/{len(both)}")


def run_pairs(model, workers, smoke, sys_a, name_a, out_path):
    """Judge sys_a vs base on closeness, both orderings."""
    base = load_jsonl(str(GEN / BASE_FILE))
    slugs = sorted(set(base) & set(sys_a))
    if smoke:
        slugs = slugs[:smoke]
    src, refs, keep = {}, {}, []
    for s in slugs:
        try:
            src[s] = norm((ART / f"{s}.ro.0.txt").read_text())
            refs[s] = (norm((ART / f"{s}.ro.3.txt").read_text()),
                       norm((ART / f"{s}.ro.4.txt").read_text()))
            keep.append(s)
        except FileNotFoundError:
            continue
    slugs = keep
    done = set()
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done.add((r["slug"], r["order"]))
    tasks = [(s, o) for s in slugs for o in (f"{name_a}_first", "base_first")
             if (s, o) not in done]
    print(f"{len(tasks)} judgments to run ({len(done)} done), model={model}", flush=True)
    lock = threading.Lock()
    nok = nerr = 0
    t0 = time.time()

    def run(task):
        slug, order = task
        ref_mid, ref_easy = refs[slug]
        a, b = ((sys_a[slug], base[slug]) if order == f"{name_a}_first"
                else (base[slug], sys_a[slug]))
        v = call_judge(model, src[slug], ref_mid, ref_easy, a, b)
        lab = {"A": name_a if order == f"{name_a}_first" else "base",
               "B": "base" if order == f"{name_a}_first" else name_a, "tie": "tie"}
        return {"slug": slug, "order": order, "model": model,
                "winner": lab[v["closer"]], "reason": v.get("reason", "")}

    with open(out_path, "a") as f, ThreadPoolExecutor(max_workers=workers) as ex:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="glm-5.1:cloud")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--validate", action="store_true",
                    help="sanity pair: Nemotron-Newsela vs 3B baseline (judge should overwhelmingly pick NEM)")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    if args.summarize:
        if OUT.exists():
            summarize(OUT, "surg")
        if OUT_VAL.exists():
            print("--- validation pair ---")
            summarize(OUT_VAL, "nem")
        return

    if args.validate:
        nem = load_nem("nemotron-ro-newsela-baseline")
        if not nem:
            print("no Nemotron-Newsela RO outputs found", file=sys.stderr); return
        run_pairs(args.model, args.workers, args.smoke, nem, "nem", OUT_VAL)
        summarize(OUT_VAL, "nem")
        return

    surg = load_jsonl(glob.glob(str(GEN / SURG_GLOB))[0])
    run_pairs(args.model, args.workers, args.smoke, surg, "surg", OUT)
    summarize(OUT, "surg")


if __name__ == "__main__":
    main()
