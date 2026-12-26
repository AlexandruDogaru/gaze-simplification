"""Nemotron + RR-surgical arm, run locally (RR scorer on Mac CPU, Nemotron
draft + window rewrites via Ollama cloud).

Mirrors the Llama `surg` arm exactly but swaps the model:
  1. Nemotron draft using Llama's *simple* prompt (apples-to-apples).
  2. local RR scorer (GPT-2 rr_only.pt) picks the worst sentences.
  3. Nemotron rewrites each high-RR window (window mode, same prompt text).
  4. splice.

Also writes a matched Nemotron-simple baseline (draft only, no surgical),
so we get the paired pair: nemotron-simple vs nemotron-simple+RR.

Reuses the production SurgicalRewriter targeting/splice/guard logic; only
_build_window_prompt and _llm_rewrite are overridden to hit Ollama.

Two output JSONLs in results/ (same schema as the other arms):
  nemotron-simple-baseline.jsonl
  nemotron-simple-surgical-rr.jsonl

Usage:
  python3 gen_nemotron_rr_surgical.py [--smoke N] [--model nemotron-3-ultra:cloud]
Resumable: skips slugs already in each output file.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
GGTG = HERE / "gaze-guided-text-generation"
sys.path.insert(0, str(GGTG))

from gaze.gaze_score import GazeScorer            # noqa: E402
from gaze.surgical import SurgicalRewriter, split_sentences, join_sentences  # noqa: E402

RES = HERE / "results"
ART = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
NEM_DIR = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron/outputs/generated")
OLLAMA_URL = "http://localhost:11434/api/chat"

# Llama's "simple" draft prompt — verbatim, so the Nemotron draft is the
# apples-to-apples parallel to the Llama surg arm's draft.
SIMPLE_PROMPT = (
    "Rewrite the article below in simpler English. Output only the rewritten "
    "article — no preamble, no title, no commentary.\n\nARTICLE:\n\"\"\"\n"
    "{article}\n\"\"\""
)

# Same window-rewrite instruction the surgical rewriter uses for Llama.
WINDOW_PROMPT = (
    "Rewrite the passage below in simpler English so it is easier to read. "
    "You may split long sentences into shorter ones, or merge short sentences "
    "if that helps. Keep all the facts the same. "
    "Output only the rewritten passage, nothing else.\n\nPassage to rewrite:\n"
    "\"\"\"\n{passage}\n\"\"\""
)


def ollama_chat(model: str, prompt: str, *, temperature: float = 0.2,
                max_tokens: int = 1200, timeout: int = 600,
                max_retries: int = 6) -> str:
    """Call Ollama Cloud, retrying on HTTP errors AND empty content.

    Ollama Cloud occasionally returns an empty body or a 429 under load; the
    earlier version wrote those straight through as empty drafts. Retry with
    backoff (longer for 429) and only give up after max_retries.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    data = json.dumps(payload).encode()
    last_reason = "?"
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                OLLAMA_URL, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode())
            content = (raw.get("message", {}).get("content") or "").strip()
            if content:
                return content
            last_reason = f"empty content (done_reason={raw.get('done_reason')})"
            sleep_s = 15 * attempt
        except urllib.error.HTTPError as e:
            last_reason = f"HTTP {getattr(e, 'code', '?')}"
            sleep_s = (30 * attempt) if getattr(e, "code", None) == 429 else (5 * attempt)
        except Exception as e:  # noqa: BLE001
            last_reason = repr(e)
            sleep_s = 5 * attempt
        if attempt < max_retries:
            print(f"    [ollama_chat retry {attempt}/{max_retries}: {last_reason}; "
                  f"sleeping {sleep_s}s]", file=sys.stderr, flush=True)
            time.sleep(sleep_s)
    raise RuntimeError(f"ollama_chat failed after {max_retries} attempts: {last_reason}")


class OllamaSurgicalRewriter(SurgicalRewriter):
    """SurgicalRewriter whose window rewrites are produced by an Ollama model.

    Reuses score_sentences / _pick_targets / _merge_target_windows / splice
    and the fidelity guard from the parent unchanged. Only the LM call differs.
    """

    def __init__(self, scorer: GazeScorer, ollama_model: str, *, concurrency: int = 4, **kw):
        # lm/tok are unused for generation here, but score_sentences needs the
        # scorer's own tokenizer (via self.scorer), so pass placeholders.
        super().__init__(lm=None, lm_tokenizer=scorer.tokenizer, scorer=scorer, **kw)
        self.ollama_model = ollama_model
        self.concurrency = concurrency

    def _rewrite_one(self, passage: str) -> str | None:
        """Rewrite a single passage via Ollama; None on failure/too-short."""
        original_len = len(passage)
        try:
            # +1000 headroom for Nemotron's thinking tokens (else done_reason=length
            # can yield an empty rewrite that falls back to the original passage).
            text = ollama_chat(self.ollama_model, WINDOW_PROMPT.format(passage=passage),
                               max_tokens=max(200, len(passage)) + 1000)
        except Exception as e:  # noqa: BLE001
            print(f"    [window rewrite error: {e!r}] keeping original", file=sys.stderr)
            return None
        text = self._strip_meta(text).strip().strip('"').strip("'").strip()
        text = re.sub(r"^[-*•]\s*", "", text)
        if not text or len(text) < 0.2 * original_len:
            return None
        return text

    def rewrite(self, draft, *, top_frac=0.20, floor_k=2, cap_k=5, min_rr=0.15,
                max_iters=1, mode="window", window_radius=1, verbose=False):
        """Window-mode rewrite with the window LM calls fired CONCURRENTLY.

        Windows are non-overlapping (merge_target_windows guarantees it) and
        each rewrite depends only on its own draft span, so they're independent.
        We rewrite all of them in parallel, then splice right-to-left so the
        length-changing replacements don't shift earlier indices.
        Single iteration only (max_iters>1 falls back to the sequential parent).
        """
        import time as _t
        if mode != "window" or max_iters != 1:
            return super().rewrite(draft, top_frac=top_frac, floor_k=floor_k,
                                    cap_k=cap_k, min_rr=min_rr, max_iters=max_iters,
                                    mode=mode, window_radius=window_radius, verbose=verbose)
        t0 = _t.time()
        from gaze.surgical import SurgicalStats
        sents = split_sentences(draft)
        stats = SurgicalStats(n_sentences=len(sents))
        rr_scores = self.score_sentences(sents)
        stats.rr_per_iter.append(list(rr_scores))
        targets = self._pick_targets(sents, rr_scores, top_frac=top_frac,
                                     floor_k=floor_k, cap_k=cap_k, min_rr=min_rr)
        stats.n_rewrites_per_iter.append(len(targets))
        windows = self._merge_target_windows(targets, window_radius, len(sents)) if targets else []
        passages = [join_sentences(sents[s:e]) for s, e in windows]

        # fire all window rewrites concurrently
        results = [None] * len(passages)
        if passages:
            with ThreadPoolExecutor(max_workers=self.concurrency) as ex:
                for i, res in enumerate(ex.map(self._rewrite_one, passages)):
                    results[i] = res

        # splice right-to-left; fall back to draft span on failure
        new_sents = list(sents)
        for (start, end), rewritten_text in sorted(zip(windows, results),
                                                   key=lambda x: -x[0][0]):
            if rewritten_text is None:
                continue
            new = split_sentences(rewritten_text) or sents[start:end]
            new_sents = new_sents[:start] + new + new_sents[end:]
        stats.elapsed_s = _t.time() - t0
        return {
            "text": join_sentences(new_sents),
            "n_sentences": stats.n_sentences,
            "n_rewrites_per_iter": stats.n_rewrites_per_iter,
            "max_rr_per_iter": [max(r) if r else 0.0 for r in stats.rr_per_iter],
            "mean_rr_per_iter": [sum(r) / len(r) if r else 0.0 for r in stats.rr_per_iter],
            "elapsed_s": stats.elapsed_s,
        }


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["slug"] for l in path.read_text().splitlines() if l.strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nemotron-3-ultra:cloud")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--top-frac", type=float, default=0.20)
    ap.add_argument("--floor-k", type=int, default=2)
    ap.add_argument("--cap-k", type=int, default=5)
    ap.add_argument("--min-rr", type=float, default=0.15)
    ap.add_argument("--window-radius", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=4,
                    help="parallel Ollama window-rewrite calls per article")
    args = ap.parse_args()

    # slugs = the 200 v3 slugs (use the base arm as the canonical list)
    base_arm = next(RES.glob("llama3b-simple-baseline-wf0-wr0-gate0-beam8.jsonl"))
    slugs = sorted({json.loads(l)["slug"] for l in base_arm.read_text().splitlines() if l.strip()})
    if args.smoke:
        slugs = slugs[: args.smoke]

    print("loading RR scorer on CPU...", flush=True)
    scorer = GazeScorer(GGTG / "models/trf_gaze_model.pt",
                        GGTG / "models/rr_only.pt", torch.device("cpu"))
    rewriter = OllamaSurgicalRewriter(scorer, args.model, concurrency=args.concurrency)

    base_out = RES / "nemotron-simple-baseline.jsonl"
    surg_out = RES / "nemotron-simple-surgical-rr.jsonl"
    done_base, done_surg = load_done(base_out), load_done(surg_out)

    bf = open(base_out, "a")
    sf = open(surg_out, "a")
    t0 = time.time()
    for i, slug in enumerate(slugs, 1):
        try:
            src = (ART / f"{slug}.en.0.txt").read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            continue

        # --- draft (Nemotron, simple prompt) ---
        if slug in done_base and slug in done_surg:
            continue
        draft = ollama_chat(args.model, SIMPLE_PROMPT.format(article=src),
                            max_tokens=1200)
        if slug not in done_base:
            bf.write(json.dumps({
                "slug": slug, "model": args.model, "prompt": "simple",
                "input_text": src, "output_text": draft,
                "source_words": len(src.split()), "output_words": len(draft.split()),
            }, ensure_ascii=False) + "\n")
            bf.flush()

        # --- RR-surgical on the draft (Nemotron rewrites windows) ---
        if slug not in done_surg:
            surg = rewriter.rewrite(
                draft, top_frac=args.top_frac, floor_k=args.floor_k,
                cap_k=args.cap_k, min_rr=args.min_rr, max_iters=1,
                mode="window", window_radius=args.window_radius,
            )
            sf.write(json.dumps({
                "slug": slug, "model": args.model, "prompt": "simple+rr-surgical",
                "input_text": src, "draft_text": draft, "output_text": surg["text"],
                "n_sentences": surg["n_sentences"],
                "n_rewrites_per_iter": surg["n_rewrites_per_iter"],
                "source_words": len(src.split()), "draft_words": len(draft.split()),
                "output_words": len(surg["text"].split()),
            }, ensure_ascii=False) + "\n")
            sf.flush()

        el = time.time() - t0
        print(f"  [{i}/{len(slugs)}] {slug}: draft {len(draft.split())}w -> "
              f"surg {len(surg['text'].split()) if slug not in done_surg else '-'}w "
              f"({el/60:.1f}min)", flush=True)

    print(f"done: {base_out.name}, {surg_out.name}")


if __name__ == "__main__":
    main()
