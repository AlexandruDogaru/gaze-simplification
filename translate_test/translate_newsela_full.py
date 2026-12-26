"""Translate the full Newsela en_all corpus into Romanian.

Resumable via manifest.json. Concurrent workers with a shared Translator.
Backs off on errors; retries failed files on the next run.

Usage:
    python translate_newsela_full.py                 # translate everything not yet done
    python translate_newsela_full.py --limit 200     # cap this run
    python translate_newsela_full.py --workers 8     # tune concurrency
    python translate_newsela_full.py --retry-failed  # re-attempt previously failed files
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from googletrans import Translator

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "newsela_exploration/splits_with_5v/en_all"
OUT_DIR = ROOT / "translate_test/ro_all"
MANIFEST = ROOT / "translate_test/manifest.json"


def load_manifest():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"done": [], "failed": {}}


def save_manifest(m):
    tmp = MANIFEST.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, indent=2))
    tmp.replace(MANIFEST)


async def translate_file(translator: Translator, src_path: Path, dst_path: Path,
                         max_retries: int = 3) -> tuple[bool, str]:
    lines = src_path.read_text(encoding="utf-8").splitlines()
    nonblank = [(i, ln) for i, ln in enumerate(lines) if ln.strip()]
    if not nonblank:
        dst_path.write_text("", encoding="utf-8")
        return True, "empty"

    texts = [ln for _, ln in nonblank]
    last_err = ""
    for attempt in range(max_retries):
        try:
            results = await translator.translate(texts, src="en", dest="ro")
            out_lines = list(lines)
            for (idx, _), res in zip(nonblank, results):
                out_lines[idx] = res.text
            dst_path.write_text("\n".join(out_lines), encoding="utf-8")
            return True, "ok"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            await asyncio.sleep(2 ** attempt)  # 1s, 2s, 4s
    return False, last_err


async def worker(name: str, queue: asyncio.Queue, translator: Translator,
                 manifest: dict, lock: asyncio.Lock, stats: dict, verbose: bool,
                 total: int, t0: float, log_every: int):
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            return
        fname = item
        src = SRC_DIR / fname
        dst = OUT_DIR / fname.replace(".en.", ".ro.")
        success, status = await translate_file(translator, src, dst)
        async with lock:
            if success:
                stats["ok"] += 1
                if fname not in manifest["done"]:
                    manifest["done"].append(fname)
                manifest["failed"].pop(fname, None)
                if verbose:
                    print(f"  ok  {fname}", flush=True)
            else:
                stats["fail"] += 1
                manifest["failed"][fname] = status
                print(f"  FAIL {fname} -> {status}", flush=True)

            done_now = stats["ok"] + stats["fail"]
            if done_now % log_every == 0 or done_now == total:
                save_manifest(manifest)
                elapsed = time.time() - t0
                rate = done_now / elapsed if elapsed > 0 else 0
                eta = (total - done_now) / rate if rate > 0 else float("inf")
                print(f"  progress: {done_now}/{total} | ok={stats['ok']} fail={stats['fail']} "
                      f"| {elapsed:.0f}s | {rate:.2f} files/s | eta {eta/60:.1f}min",
                      flush=True)
        queue.task_done()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="cap files this run (default: all remaining)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--retry-failed", action="store_true",
                    help="also re-attempt files in manifest.failed")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--log-every", type=int, default=50,
                    help="print progress and save manifest every N files")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    done = set(manifest["done"])
    failed = set(manifest["failed"].keys())

    all_files = sorted(p.name for p in SRC_DIR.iterdir() if p.suffix == ".txt")
    pending = [f for f in all_files if f not in done]
    if not args.retry_failed:
        pending = [f for f in pending if f not in failed]

    if args.limit:
        pending = pending[: args.limit]

    print(f"corpus: {len(all_files)} | done: {len(done)} | previously failed: {len(failed)} "
          f"| this run: {len(pending)} | workers: {args.workers}")
    if not pending:
        print("nothing to do")
        return 0

    translator = Translator()
    queue: asyncio.Queue = asyncio.Queue()
    for f in pending:
        queue.put_nowait(f)
    for _ in range(args.workers):
        queue.put_nowait(None)

    lock = asyncio.Lock()
    stats = {"ok": 0, "fail": 0}
    t0 = time.time()

    workers = [asyncio.create_task(
        worker(f"w{i}", queue, translator, manifest, lock, stats, args.verbose,
               len(pending), t0, args.log_every))
        for i in range(args.workers)]

    try:
        await asyncio.gather(*workers)
    finally:
        async with lock:
            save_manifest(manifest)

    elapsed = time.time() - t0
    print(f"done: ok={stats['ok']} fail={stats['fail']} in {elapsed:.0f}s ({stats['ok']/elapsed:.2f} files/s)")
    return 0 if stats["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
