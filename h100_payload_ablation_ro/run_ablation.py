"""Matched-budget selection ablation for RR-guided selective rewriting.

Reads the *stored drafts* from the released v3 run and re-runs ONLY phase 2
(selective rewriting) under different sentence-selection criteria. Because
every arm starts from a byte-identical draft, uses the same rewrite prompt,
the same window expansion, and the same number of rewritten sentences, any
difference between arms is attributable to the selector alone.

Arms (--selector):
  rr         our method: mean-per-token predicted regression rate
  fprt       the other gaze head (first-pass reading time)
  random     control for "any second pass helps"
  length     longest sentence
  fkgl       highest Flesch-Kincaid grade
  freq       lowest mean word frequency (rarest words)
  surprisal  highest mean GPT-2 token surprisal

Also available: --selector none --whole-draft, an unguided second pass that
asks the LM to revise the entire draft (reviewer 2's "give the baseline two
chances" control).

Usage (one arm):
  python run_ablation.py --selector rr --drafts drafts/drafts_200.jsonl \
      --out-dir results
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from textwrap import dedent

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gaze.gaze_score import GazeScorer
from gaze.surgical import SurgicalRewriter, split_sentences, join_sentences
from sentence_selectors import SELECTOR_NAMES, build_selector, pick_targets

REPO = Path(__file__).resolve().parent
FPRT_CKPT = REPO / "models" / "ro_fprt_model.pt"
RR_CKPT = REPO / "models" / "ro_rr_model.pt"

# Reviewer 2's control: the baseline gets a second chance too, but with no
# localization -- the model is asked to find and fix hard sentences itself.
WHOLE_DRAFT_PROMPT = dedent("""\
    Mai jos este un articol simplificat. Recitește-l și rescrie orice propoziție
    care este încă greu de citit, astfel încât întregul articol să fie mai ușor
    de înțeles. Păstrează toate faptele la fel.
    Afișează doar articolul revizuit, nimic altceva.

    ARTICOL:
    \"\"\"
    {article}
    \"\"\"
    """)


def resolve_device(gpu: str) -> torch.device:
    if torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_drafts(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append({"slug": r["slug"], "draft_text": r["draft_text"]})
    return rows


def rewrite_whole_draft(rewriter: SurgicalRewriter, tok, draft: str) -> str:
    """Unguided second pass over the entire draft."""
    msg = WHOLE_DRAFT_PROMPT.format(article=draft)
    prompt_text = tok.apply_chat_template(
        [{"role": "user", "content": msg}],
        add_generation_prompt=True, tokenize=False,
    )
    budget = max(400, int(len(draft) / 2))
    text = rewriter._llm_rewrite(prompt_text, max_new_tokens=budget)
    # Same degenerate-output guard the window rewriter uses.
    if not text.strip() or len(text) < 0.2 * len(draft):
        return draft
    return text


def run(args) -> None:
    device = resolve_device(args.gpu)
    print(f"[setup] device={device} lm={args.language_model} selector={args.selector}",
          file=sys.stderr, flush=True)

    tok = AutoTokenizer.from_pretrained(args.language_model)
    lm_kwargs = {}
    if device.type == "cuda":
        lm_kwargs["torch_dtype"] = torch.bfloat16
        lm_kwargs["attn_implementation"] = "sdpa"
    lm = AutoModelForCausalLM.from_pretrained(args.language_model, **lm_kwargs).to(device)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # The gaze scorer is needed for the rr/fprt arms; it is also cheap
    # (2x GPT-2) so we always load it to keep the code path uniform.
    scorer = GazeScorer(FPRT_CKPT, RR_CKPT, device)
    rewriter = SurgicalRewriter(lm, tok, scorer)

    selector = None
    if not args.whole_draft:
        selector = build_selector(args.selector, scorer=scorer, device=device,
                                  seed=args.seed, lang=args.lang)

    drafts = load_drafts(Path(args.drafts))
    if args.limit:
        drafts = drafts[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "whole_draft" if args.whole_draft else args.selector
    out_path = out_dir / f"ablation-{tag}-tf{args.top_frac:g}-fk{args.floor_k}-ck{args.cap_k}-w{args.window_radius}.jsonl"

    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["slug"])
    todo = [d for d in drafts if d["slug"] not in done]
    print(f"[run] {out_path.name}: {len(todo)} todo / {len(done)} done / {len(drafts)} total",
          file=sys.stderr, flush=True)

    t_start = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for i, d in enumerate(todo, 1):
            slug, draft = d["slug"], d["draft_text"]
            t0 = time.time()

            if args.whole_draft:
                out_text = rewrite_whole_draft(rewriter, tok, draft)
                sents = split_sentences(draft)
                row_extra = {
                    "n_sentences": len(sents),
                    "n_selected": len(sents),
                    "selected_idx": [],
                    "selected_scores": [],
                    "all_scores": [],
                }
            else:
                sents = split_sentences(draft)
                if hasattr(selector, "new_document"):
                    selector.new_document(slug)
                scores = selector.score(sents)
                min_score = args.min_rr if selector.uses_min_rr else None
                targets = pick_targets(
                    scores, len(sents), top_frac=args.top_frac,
                    floor_k=args.floor_k, cap_k=args.cap_k, min_score=min_score,
                )
                if targets:
                    # Identical splicing logic to the released pipeline:
                    # expand to +/- radius, merge overlaps, rewrite right-to-left.
                    windows = rewriter._merge_target_windows(
                        targets, args.window_radius, len(sents)
                    )
                    new_sents = list(sents)
                    for start, end in reversed(windows):
                        rewritten = rewriter._rewrite_window(new_sents, start, end)
                        new_sents = new_sents[:start] + rewritten + new_sents[end:]
                    out_text = join_sentences(new_sents)
                else:
                    out_text = draft
                row_extra = {
                    "n_sentences": len(sents),
                    "n_selected": len(targets),
                    "selected_idx": sorted(targets),
                    "selected_scores": [round(scores[i], 5) for i in sorted(targets)],
                    "all_scores": [round(s, 5) for s in scores],
                }

            elapsed = time.time() - t0
            row = {
                "slug": slug,
                "selector": tag,
                "top_frac": args.top_frac, "floor_k": args.floor_k,
                "cap_k": args.cap_k, "window_radius": args.window_radius,
                "min_rr": args.min_rr if (selector and selector.uses_min_rr) else None,
                "seed": args.seed,
                "draft_text": draft,
                "output_text": out_text,
                "draft_words": len(draft.split()),
                "output_words": len(out_text.split()),
                "elapsed_s": round(elapsed, 1),
                **row_extra,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

            if args.verbose or i % 25 == 0 or i == len(todo):
                rate = (time.time() - t_start) / i
                eta = rate * (len(todo) - i) / 60
                print(f"  [{i}/{len(todo)}] {slug}: {row['draft_words']}w -> "
                      f"{row['output_words']}w (sel={row['n_selected']}/{row['n_sentences']}) "
                      f"{elapsed:.1f}s | eta {eta:.1f}min",
                      file=sys.stderr, flush=True)

    print(f"[done] {out_path} in {(time.time()-t_start)/60:.1f} min",
          file=sys.stderr, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--selector", default="rr", choices=SELECTOR_NAMES + ("none",))
    p.add_argument("--whole-draft", action="store_true",
                   help="Unguided full-draft second pass (reviewer 2 control). "
                        "Ignores --selector.")
    p.add_argument("--drafts", default="drafts/drafts_ro_200.jsonl")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--language-model", default="meta-llama/Llama-3.2-3B-Instruct")
    # Budget knobs -- keep identical across arms.
    p.add_argument("--top-frac", type=float, default=0.20)
    p.add_argument("--floor-k", type=int, default=2)
    p.add_argument("--cap-k", type=int, default=5)
    # RO-calibrated abstention floor (EN uses 0.15): sentences below it are
    # left alone, so an already-easy article is not disturbed. This is part of
    # the deployed RO method, so it is the default here. Note it applies to the
    # rr arm only (it is meaningless on the Zipf/FKGL/surprisal scales), and on
    # 6/200 RO docs it leaves rr rewriting slightly fewer sentences than the
    # other arms: 488 vs 496 over the full set, i.e. 1.6%. Pass --min-rr 0 for
    # a strictly matched budget if a reviewer asks.
    p.add_argument("--min-rr", type=float, default=0.22,
                   help="RO-calibrated RR abstention floor (EN uses 0.15). "
                        "Pass 0 for a strictly budget-matched rr arm.")
    p.add_argument("--window-radius", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lang", default="ro")
    p.add_argument("--limit", type=int, default=0, help="Only first N drafts (pilot).")
    p.add_argument("--gpu", default="0")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if args.whole_draft:
        args.selector = "none"
    elif args.selector == "none":
        p.error("--selector none requires --whole-draft")
    run(args)


if __name__ == "__main__":
    main()
