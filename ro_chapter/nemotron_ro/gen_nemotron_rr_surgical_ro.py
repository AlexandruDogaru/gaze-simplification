"""Romanian Nemotron-Ultra upper-baseline, run LOCALLY (RR scorer on Mac CPU,
Nemotron draft + window rewrites via Ollama cloud).

Romanian mirror of ../../h100_payload_v3/gen_nemotron_rr_surgical.py. Same two
arms, same SurgicalRewriter machinery — only the language-bound knobs change:

  EN  -> RO
  ---------------------------------------------------------------------------
  RR scorer  : GPT-2 (rr_only.pt, logit+sigmoid)
             -> RoGPT2-base (ro_rr_model.pt, REGRESSION, NO sigmoid)  [bundle]
  prompts    : English simple / window  -> Romanian simple / window
  MIN_RR     : 0.15  -> 0.22  (verified on real RO data, THRESHOLD_DECISION.md)
  sources    : <slug>.en.0.txt  -> ro_sources/<slug>.ro.0.txt
  slugs      : v3 200-list (from a results file) -> ro_slugs_en200.txt (same 200)

Backend stays Ollama Cloud `nemotron-3-ultra:cloud` (already pulled locally), so
this is the Romanian *upper-baseline* (strong model) against which the Llama-3B
RO arms are compared. The Nemotron arm does NOT run on the H100 — per the
project rule, Ollama generation + CPU RR scoring happen on the Mac.

Two output JSONLs in outputs/ (same schema as the EN Nemotron arm):
  nemotron-ro-simple-baseline.jsonl        (draft only)
  nemotron-ro-simple-surgical-rr.jsonl     (draft + RR-surgical)

Usage:
  python3 gen_nemotron_rr_surgical_ro.py [--smoke N] [--model nemotron-3-ultra:cloud]
Resumable: skips slugs already present in each output file.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RO_CHAPTER = HERE.parent
BUNDLE = RO_CHAPTER / "h100_payload_ro"
GGTG = BUNDLE / "gaze-guided-text-generation"
sys.path.insert(0, str(GGTG))

from gaze.gaze_score import GazeScorer            # noqa: E402  (RO RoGPT2 scorer)
from gaze.surgical import SurgicalRewriter, split_sentences, join_sentences  # noqa: E402

OUT = HERE / "outputs"
ART = BUNDLE / "ro_sources"
SLUGS_FILE = BUNDLE / "ro_slugs_en200.txt"
FPRT_CKPT = GGTG / "models" / "ro_fprt_model.pt"
RR_CKPT = GGTG / "models" / "ro_rr_model.pt"
OLLAMA_URL = "http://localhost:11434/api/chat"

# RO "simple" draft prompt — verbatim from the Llama RO baseline arm
# (generate_simplification_baseline.py PROMPTS["simple"]), so the Nemotron draft
# is the apples-to-apples Romanian parallel to the Llama surg arm's draft.
SIMPLE_PROMPT = (
    "Rescrie articolul de mai jos într-o română mai simplă, astfel încât un "
    "copil mic (între 7 și 9 ani) să îl poată citi. Afișează doar articolul "
    "rescris — fără preambul, fără titlu, fără comentarii.\n\nARTICOL:\n"
    "\"\"\"\n{article}\n\"\"\""
)

# Romanian translation of the surgical window-rewrite instruction (parallel to
# the EN WINDOW_PROMPT used by the surgical rewriter).
WINDOW_PROMPT = (
    "Rescrie pasajul de mai jos astfel încât să fie mai ușor de citit pentru un "
    "copil mic (între 7 și 9 ani). Poți împărți propozițiile lungi în propoziții "
    "mai scurte, sau combina propoziții scurte dacă asta ajută. Păstrează toate "
    "faptele neschimbate. Afișează doar pasajul rescris, nimic altceva.\n\n"
    "Pasaj de rescris:\n\"\"\"\n{passage}\n\"\"\""
)


def ollama_chat(model: str, prompt: str, *, temperature: float = 0.2,
                max_tokens: int = 1200, timeout: int = 600) -> str:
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


class OllamaSurgicalRewriter(SurgicalRewriter):
    """SurgicalRewriter whose window rewrites are produced by an Ollama model.

    Reuses score_sentences / _pick_targets / _merge_target_windows / splice and
    the fidelity guard from the parent unchanged. Only the LM call differs.
    Identical to the EN version — the RO behavior comes entirely from the RO
    scorer (passed in) and the Romanian WINDOW_PROMPT.
    """

    def __init__(self, scorer: GazeScorer, ollama_model: str, *, concurrency: int = 4, **kw):
        super().__init__(lm=None, lm_tokenizer=scorer.tokenizer, scorer=scorer, **kw)
        self.ollama_model = ollama_model
        self.concurrency = concurrency

    def _rewrite_one(self, passage: str) -> str | None:
        original_len = len(passage)
        try:
            text = ollama_chat(self.ollama_model, WINDOW_PROMPT.format(passage=passage),
                               max_tokens=max(200, len(passage)))
        except Exception as e:  # noqa: BLE001
            print(f"    [window rewrite error: {e!r}] keeping original", file=sys.stderr)
            return None
        text = self._strip_meta(text).strip().strip('"').strip("'").strip()
        text = re.sub(r"^[-*•]\s*", "", text)
        if not text or len(text) < 0.2 * original_len:
            return None
        return text

    def rewrite(self, draft, *, top_frac=0.20, floor_k=2, cap_k=5, min_rr=0.22,
                max_iters=1, mode="window", window_radius=1, verbose=False):
        """Window-mode rewrite with the window LM calls fired CONCURRENTLY."""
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

        results = [None] * len(passages)
        if passages:
            with ThreadPoolExecutor(max_workers=self.concurrency) as ex:
                for i, res in enumerate(ex.map(self._rewrite_one, passages)):
                    results[i] = res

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
    ap.add_argument("--min-rr", type=float, default=0.22)   # <-- RO (was 0.15 EN)
    ap.add_argument("--window-radius", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=4,
                    help="parallel Ollama window-rewrite calls per article")
    ap.add_argument("--slugs-file", default=None,
                    help="override slug list (default: the 200 ro_slugs_en200.txt). "
                         "Used for sharding: point each shard at its own slug subset.")
    ap.add_argument("--out-suffix", default="",
                    help="suffix for per-shard output files, e.g. '.shard0' -> "
                         "nemotron-ro-simple-baseline.shard0.jsonl. Merge shards after.")
    args = ap.parse_args()

    # slugs = the SAME 200 as every other RO arm (or a shard subset via --slugs-file)
    slugs_path = Path(args.slugs_file) if args.slugs_file else SLUGS_FILE
    slugs = [l.strip() for l in slugs_path.read_text().splitlines() if l.strip()]
    if args.smoke:
        slugs = slugs[: args.smoke]

    print("loading RO RR scorer (RoGPT2-base) on CPU...", flush=True)
    scorer = GazeScorer(FPRT_CKPT, RR_CKPT, torch.device("cpu"))
    rewriter = OllamaSurgicalRewriter(scorer, args.model, concurrency=args.concurrency)

    OUT.mkdir(parents=True, exist_ok=True)
    sfx = args.out_suffix
    base_out = OUT / f"nemotron-ro-simple-baseline{sfx}.jsonl"
    surg_out = OUT / f"nemotron-ro-simple-surgical-rr{sfx}.jsonl"
    done_base, done_surg = load_done(base_out), load_done(surg_out)

    bf = open(base_out, "a")
    sf = open(surg_out, "a")
    t0 = time.time()
    for i, slug in enumerate(slugs, 1):
        try:
            src = (ART / f"{slug}.ro.0.txt").read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            print(f"  [{i}/{len(slugs)}] {slug}: SKIP (no RO source)", flush=True)
            continue

        if slug in done_base and slug in done_surg:
            continue

        # --- draft (Nemotron, RO simple prompt) ---
        draft = ollama_chat(args.model, SIMPLE_PROMPT.format(article=src), max_tokens=1200)
        if slug not in done_base:
            bf.write(json.dumps({
                "slug": slug, "model": args.model, "prompt": "simple",
                "input_text": src, "output_text": draft,
                "source_words": len(src.split()), "output_words": len(draft.split()),
            }, ensure_ascii=False) + "\n")
            bf.flush()

        # --- RR-surgical on the draft (Nemotron rewrites high-RR windows) ---
        surg = None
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
              f"surg {len(surg['text'].split()) if surg else '-'}w "
              f"({el/60:.1f}min)", flush=True)

    print(f"done: {base_out.name}, {surg_out.name}")


if __name__ == "__main__":
    main()
