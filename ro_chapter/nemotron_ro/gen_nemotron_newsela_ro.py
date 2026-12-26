"""Romanian Nemotron-Ultra UPPER-BASELINE with the heavily-engineered Newsela
prompt — the RO counterpart of the EN scorecard `NEM` row.

Single arm: Nemotron-Ultra simplifies each RO source directly using the full
Romanian Newsela-editor prompt (from simplification_eval_nemotron/nemotron_client_ro.py,
SIMPLIFY_PROMPT). NO surgical, NO RR scorer — this is the standalone strong-model
ceiling, distinct from the simple-prompt headroom arms (gen_nemotron_rr_surgical_ro.py).

  EN scorecard NEM  -> this is the RO equivalent (same Newsela-editor prompt, RO).

Runs LOCALLY via Ollama Cloud `nemotron-3-ultra:cloud` (not H100). Same 200 slugs
(ro_slugs_en200.txt), same `ro_sources/<slug>.ro.0.txt` text as every other RO arm.

Output: outputs/nemotron-ro-newsela-baseline.jsonl  (one row per slug, same schema
family as the simple-prompt baseline). Resumable: skips slugs already present with
a NON-EMPTY output (so transient-empty rows can be re-run after stripping them).

Notes from the simple-prompt run:
  * max_tokens=4096 (not 1200) — the Newsela prompt + long sources need headroom;
    the 1200-token simple run left 6 long sources empty.
  * Shardable via --slugs-file / --out-suffix for parallel processes; keep the
    concurrency modest (the simple run's only failures were transient cloud
    hiccups under ~20 in-flight calls, all recovered on serial retry).

Usage:
  python3 gen_nemotron_newsela_ro.py [--smoke N] [--slugs-file F] [--out-suffix S]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RO_CHAPTER = HERE.parent
BUNDLE = RO_CHAPTER / "h100_payload_ro"
# reuse the locked Romanian Newsela-editor prompt from the client
sys.path.insert(0, str(RO_CHAPTER.parent / "simplification_eval_nemotron"))
from nemotron_client_ro import SIMPLIFY_PROMPT, MODEL, OLLAMA_URL  # noqa: E402

OUT = HERE / "outputs"
ART = BUNDLE / "ro_sources"
SLUGS_FILE = BUNDLE / "ro_slugs_en200.txt"


def ollama_chat(model: str, prompt: str, *, temperature: float = 0.2,
                max_tokens: int = 4096, timeout: int = 600) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode())
    return (raw.get("message", {}).get("content") or "").strip()


def load_done_nonempty(path: Path) -> set[str]:
    """Slugs already present WITH a non-empty output (so empties get retried)."""
    if not path.exists():
        return set()
    done = set()
    for l in path.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if (r.get("output_text") or "").strip():
            done.add(r["slug"])
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--slugs-file", default=None)
    ap.add_argument("--out-suffix", default="")
    args = ap.parse_args()

    slugs_path = Path(args.slugs_file) if args.slugs_file else SLUGS_FILE
    slugs = [l.strip() for l in slugs_path.read_text().splitlines() if l.strip()]
    if args.smoke:
        slugs = slugs[: args.smoke]

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"nemotron-ro-newsela-baseline{args.out_suffix}.jsonl"
    done = load_done_nonempty(out_path)

    f = open(out_path, "a", encoding="utf-8")
    t0 = time.time()
    for i, slug in enumerate(slugs, 1):
        if slug in done:
            continue
        try:
            src = (ART / f"{slug}.ro.0.txt").read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            print(f"  [{i}/{len(slugs)}] {slug}: SKIP (no RO source)", flush=True)
            continue

        out = ollama_chat(args.model, SIMPLIFY_PROMPT.format(article=src),
                          max_tokens=args.max_tokens)
        f.write(json.dumps({
            "slug": slug, "model": args.model, "prompt": "newsela",
            "input_text": src, "output_text": out,
            "source_words": len(src.split()), "output_words": len(out.split()),
        }, ensure_ascii=False) + "\n")
        f.flush()
        el = time.time() - t0
        flag = "" if out.strip() else "  <-- EMPTY (will retry)"
        print(f"  [{i}/{len(slugs)}] {slug}: {len(src.split())}w -> "
              f"{len(out.split())}w ({el/60:.1f}min){flag}", flush=True)

    print(f"done: {out_path.name}")


if __name__ == "__main__":
    main()
