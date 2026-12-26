"""Phase 1: generate Nemotron-Ultra simplifications for the 1000-story sample.

Parallel calls to Ollama Cloud with retry. Resumable: skips slugs whose
output file already exists. Failures are appended to outputs/failures.csv.

Run:
  readerbench/.venv/bin/python phase1_generate.py
Optional flag: --workers N (default 8)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

# Per-language config — populated in main() based on --lang.
simplify = None  # type: ignore
ART_DIR: Path
GEN_DIR: Path
FAIL_CSV: Path
LOG_CSV: Path
LANG: str = "en"

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "simplification_eval_nemotron" / "outputs"
SAMPLE = OUT_DIR / "stories_1000.txt"


def _configure_lang(lang: str) -> None:
    """Bind globals + simplify() for the chosen language."""
    global simplify, ART_DIR, GEN_DIR, FAIL_CSV, LOG_CSV, LANG
    LANG = lang
    if lang == "en":
        from nemotron_client import simplify as _s
        ART_DIR = REPO / "newsela_exploration" / "splits_with_5v" / "en_all"
        GEN_DIR = OUT_DIR / "generated"
        FAIL_CSV = OUT_DIR / "phase1_failures.csv"
        LOG_CSV = OUT_DIR / "phase1_log.csv"
    elif lang == "ro":
        from nemotron_client_ro import simplify as _s
        ART_DIR = REPO / "newsela_exploration" / "splits_with_5v" / "ro_all"
        GEN_DIR = OUT_DIR / "generated_ro"
        FAIL_CSV = OUT_DIR / "phase1_failures_ro.csv"
        LOG_CSV = OUT_DIR / "phase1_log_ro.csv"
    else:
        raise ValueError(f"Unknown lang: {lang}")
    simplify = _s
    GEN_DIR.mkdir(parents=True, exist_ok=True)

# Retry policy. 429 from Ollama Cloud needs a real cooldown — typical rate-limit
# windows reset on a minute boundary, so back off for tens of seconds, not seconds.
MAX_RETRIES = 8
BACKOFF_NON_RATELIMIT_S = 5.0     # base backoff for transient non-429 errors
BACKOFF_429_S = [30, 60, 90, 120, 180, 240, 300, 300]  # per-attempt cooldown


_log_lock = Lock()
_fail_lock = Lock()
_429_counter_lock = Lock()
_429_total = 0  # process-wide counter, for monitoring


def _append_csv(path: Path, header: list[str], row: dict) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if write_header:
            w.writeheader()
        w.writerow(row)


def _is_429(e: Exception) -> bool:
    return isinstance(e, urllib.error.HTTPError) and getattr(e, "code", None) == 429


def generate_one(slug: str) -> tuple[str, str, dict | None]:
    """Return (slug, status, info). status in {'cached','generated','failed'}."""
    global _429_total
    out_path = GEN_DIR / f"{slug}.{LANG}.nemotron.txt"
    if out_path.exists() and out_path.stat().st_size > 0:
        return slug, "cached", None

    src = (ART_DIR / f"{slug}.{LANG}.0.txt").read_text(encoding="utf-8").strip()
    last_err: Exception | None = None
    n_429 = 0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t = time.time()
            r = simplify(src, timeout=600)
            elapsed = time.time() - t
            out_text = r["output"]
            if not out_text.strip():
                raise RuntimeError(f"empty output (done_reason={r['done_reason']})")
            out_path.write_text(out_text, encoding="utf-8")
            return slug, "generated", {
                "slug": slug,
                "attempt": attempt,
                "elapsed_s": round(elapsed, 2),
                "out_tokens": r["eval_count"],
                "prompt_tokens": r["prompt_eval_count"],
                "thinking_chars": r["thinking_chars"],
                "done_reason": r["done_reason"],
                "n_words_src": len(src.split()),
                "n_words_out": len(out_text.split()),
                "n_429_for_this_slug": n_429,
            }
        except Exception as e:
            last_err = e
            if _is_429(e):
                n_429 += 1
                with _429_counter_lock:
                    _429_total += 1
                sleep_s = BACKOFF_429_S[min(attempt - 1, len(BACKOFF_429_S) - 1)]
            else:
                sleep_s = BACKOFF_NON_RATELIMIT_S * attempt
            if attempt < MAX_RETRIES:
                time.sleep(sleep_s)

    return slug, "failed", {
        "slug": slug,
        "error": repr(last_err),
        "traceback": "".join(traceback.format_exception(type(last_err), last_err, last_err.__traceback__))[-500:] if last_err else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2,
                    help="Concurrent in-flight cloud requests.")
    ap.add_argument("--lang", choices=["en", "ro"], default="en",
                    help="Source/output language. 'ro' uses the translated prompt + ro_all corpus.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap on number of stories to process this run (smoke).")
    args = ap.parse_args()
    _configure_lang(args.lang)
    print(f"Lang: {LANG} | art_dir: {ART_DIR.name} | gen_dir: {GEN_DIR.name}", flush=True)


    slugs = SAMPLE.read_text(encoding="utf-8").strip().splitlines()
    if args.limit:
        slugs = slugs[: args.limit]

    todo = [s for s in slugs if not (GEN_DIR / f"{s}.{LANG}.nemotron.txt").exists()]
    print(f"Total stories: {len(slugs)} | cached on disk: {len(slugs) - len(todo)} | todo: {len(todo)}", flush=True)
    print(f"Workers: {args.workers} | output dir: {GEN_DIR}", flush=True)

    LOG_HEADER = ["slug", "attempt", "elapsed_s", "out_tokens", "prompt_tokens", "n_429_for_this_slug",
                  "thinking_chars", "done_reason", "n_words_src", "n_words_out"]
    FAIL_HEADER = ["slug", "error", "traceback"]

    t_start = time.time()
    n_done = 0
    n_failed = 0
    elapsed_samples: list[float] = []

    if not todo:
        print("Nothing to do.", flush=True)
        return

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(generate_one, slug): slug for slug in todo}
        for fut in as_completed(futures):
            slug, status, info = fut.result()
            n_done += 1
            if status == "failed":
                n_failed += 1
                with _fail_lock:
                    _append_csv(FAIL_CSV, FAIL_HEADER, info)
                print(f"  [{n_done}/{len(todo)}] FAIL  {slug}  {info.get('error','?')[:120]}", flush=True)
            elif status == "generated":
                with _log_lock:
                    _append_csv(LOG_CSV, LOG_HEADER, info)
                elapsed_samples.append(info["elapsed_s"])
                if n_done % 5 == 0 or n_done == len(todo):
                    avg = sum(elapsed_samples[-20:]) / max(len(elapsed_samples[-20:]), 1)
                    eta_s = avg * (len(todo) - n_done) / args.workers
                    wall = time.time() - t_start
                    print(f"  [{n_done}/{len(todo)}] OK   {slug:30s}  "
                          f"recent_avg/call={avg:5.1f}s  wall={wall/60:5.1f}m  "
                          f"ETA={eta_s/60:5.1f}m  failed={n_failed}  "
                          f"429s_total={_429_total}", flush=True)

    wall = time.time() - t_start
    print(f"\nPhase 1 done in {wall/60:.1f} min. ok={n_done - n_failed}, failed={n_failed}.", flush=True)
    if n_failed:
        print(f"Failures logged to {FAIL_CSV}", flush=True)


if __name__ == "__main__":
    main()
