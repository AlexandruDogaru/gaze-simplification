"""Chained gaze-guided + surgical-rewrite simplification.

Pipeline per article:
  1. DRAFT  : entropy-gated FPRT beam search produces an initial
              simplified version (uses GazeScorer's FPRT head).
  2. POLISH : SurgicalRewriter scores each sentence by predicted RR,
              picks the worst ones, and asks the LM to rewrite them.

Outputs one JSONL per (draft-config x surgical-config) pair into
stories/output-surgical/. Schema mirrors the baseline driver and adds
surgical fields.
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

from gaze.beam_search import EntropyGatedBeamSearch
from gaze.gaze_score import GazeScorer
from gaze.surgical import SurgicalRewriter

REPO = Path(__file__).resolve().parent
DEFAULT_ART_DIR = REPO.parent / "newsela_sources"
DEFAULT_OUT_DIR = REPO / "stories" / "output-surgical"
FPRT_CKPT = REPO / "models" / "ro_fprt_model.pt"
RR_CKPT = REPO / "models" / "ro_rr_model.pt"

PROMPTS = {
    "simple": dedent("""\
        Rescrie articolul de mai jos într-o română mai simplă, astfel încât un copil mic (între 7 și 9 ani) să îl poată citi. Afișează doar articolul rescris — fără preambul, fără titlu, fără comentarii.

        ARTICOL:
        \"\"\"
        {article}
        \"\"\"
        """),
}


def resolve_device(gpu: str) -> torch.device:
    if torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_models(language_model_name: str, device: torch.device):
    print(f"[setup] device={device} lm={language_model_name}", file=sys.stderr, flush=True)
    lm_kwargs = {}
    if device.type == "cuda":
        lm_kwargs["torch_dtype"] = torch.bfloat16
        lm_kwargs["attn_implementation"] = "sdpa"
    tok = AutoTokenizer.from_pretrained(language_model_name)
    lm = AutoModelForCausalLM.from_pretrained(language_model_name, **lm_kwargs).to(device)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    scorer = GazeScorer(FPRT_CKPT, RR_CKPT, device)
    return tok, lm, scorer


def build_input_text(tokenizer, prompt_template: str, article: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_template.format(article=article)}],
        add_generation_prompt=True,
        tokenize=False,
    )


def load_slugs(args) -> list[str]:
    if args.slugs:
        return args.slugs
    if args.slugs_file:
        return [line.strip() for line in Path(args.slugs_file).read_text().splitlines() if line.strip()]
    raise SystemExit("Pass either --slugs or --slugs-file")


def read_article(art_dir: Path, slug: str) -> str:
    return (art_dir / f"{slug}.ro.0.txt").read_text(encoding="utf-8").strip()


def config_tag(wf: float, wr: float, gate: float,
               top_frac: float, floor_k: int, cap_k: int,
               min_rr: float, max_iters: int,
               mode: str, window_radius: int,
               guard_threshold: float | None = None) -> str:
    def fmt(x):
        return f"{x:g}".replace("-", "m")
    mode_tag = mode if mode == "single" else f"{mode}{window_radius}"
    guard_tag = f"-guard{fmt(guard_threshold)}" if guard_threshold is not None else ""
    return (
        f"draft_wf{fmt(wf)}-wr{fmt(wr)}-gate{fmt(gate)}_"
        f"surg-{mode_tag}-tf{fmt(top_frac)}-fk{fmt(floor_k)}-ck{fmt(cap_k)}-mr{fmt(min_rr)}-it{fmt(max_iters)}{guard_tag}"
    )


def run(args):
    device = resolve_device(args.gpu)
    tokenizer, lm, scorer = load_models(args.language_model, device)
    searcher = EntropyGatedBeamSearch(lm, tokenizer, scorer)
    rewriter = SurgicalRewriter(lm, tokenizer, scorer,
                                guard_threshold=args.guard_threshold)

    art_dir = Path(args.art_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_template = PROMPTS[args.prompt]
    slugs = load_slugs(args)

    tag = config_tag(
        args.w_fprt, args.w_rr, args.entropy_threshold,
        args.top_frac, args.floor_k, args.cap_k,
        args.min_rr, args.max_iters,
        args.mode, args.window_radius,
        args.guard_threshold,
    )
    out_path = out_dir / f"llama3b-{args.prompt}-surgical-{tag}-beam{args.beam_size}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["slug"])
    todo = [s for s in slugs if s not in done]
    print(
        f"[run] {out_path.name}\n"
        f"      draft: wf={args.w_fprt} wr={args.w_rr} gate={args.entropy_threshold}\n"
        f"      surgical: mode={args.mode} window_radius={args.window_radius} "
        f"top_frac={args.top_frac} floor={args.floor_k} cap={args.cap_k} "
        f"min_rr={args.min_rr} max_iters={args.max_iters}\n"
        f"      {len(todo)} todo / {len(done)} done / {len(slugs)} total",
        file=sys.stderr, flush=True,
    )

    with out_path.open("a", encoding="utf-8") as f:
        for i, slug in enumerate(todo, 1):
            src = read_article(art_dir, slug)
            input_text = build_input_text(tokenizer, prompt_template, src)

            # Phase 1: draft via gaze-gated beam search.
            t_draft0 = time.time()
            draft = searcher.generate(
                input_text,
                beam_size=args.beam_size,
                max_length=args.max_length,
                w_fprt=args.w_fprt,
                w_rr=args.w_rr,
                entropy_threshold=args.entropy_threshold,
                ignore_prompt=True,
                verbose=args.verbose,
            )
            t_draft = time.time() - t_draft0

            # Phase 2: surgical rewrite using RR scores.
            surg = rewriter.rewrite(
                draft["text"],
                top_frac=args.top_frac,
                floor_k=args.floor_k,
                cap_k=args.cap_k,
                min_rr=args.min_rr,
                max_iters=args.max_iters,
                mode=args.mode,
                window_radius=args.window_radius,
                verbose=args.verbose,
            )

            total_elapsed = t_draft + surg["elapsed_s"]
            row = {
                "slug": slug,
                "prompt": args.prompt,
                # draft config
                "gaze_weight": args.w_fprt,
                "w_fprt": args.w_fprt, "w_rr": args.w_rr,
                "entropy_threshold": args.entropy_threshold,
                # surgical config
                "mode": args.mode, "window_radius": args.window_radius,
                "top_frac": args.top_frac, "floor_k": args.floor_k, "cap_k": args.cap_k,
                "min_rr": args.min_rr, "max_iters": args.max_iters,
                # texts
                "input_text": input_text,
                "draft_text": draft["text"],
                "output_text": surg["text"],
                # draft stats
                "token_score": draft["token_score"],
                "fprt_score": draft["fprt_score"],
                "rr_score": draft["rr_score"],
                "n_steps": draft["n_steps"],
                "n_gated": draft["n_gated"],
                "gate_rate": draft["gate_rate"],
                "mean_entropy": draft["mean_entropy"],
                # surgical stats
                "n_sentences": surg["n_sentences"],
                "n_rewrites_per_iter": surg["n_rewrites_per_iter"],
                "max_rr_per_iter": surg["max_rr_per_iter"],
                "mean_rr_per_iter": surg["mean_rr_per_iter"],
                # fidelity guard (None when not used)
                "guard_threshold": surg["guard_threshold"],
                "n_windows_total": surg["n_windows_total"],
                "n_windows_reverted": surg["n_windows_reverted"],
                "guard_scores": [round(s, 4) for s in surg["guard_scores"]],
                # size + timing
                "source_chars": len(src),
                "source_words": len(src.split()),
                "draft_words": len(draft["text"].split()),
                "output_words": len(surg["text"].split()),
                "output_chars": len(surg["text"]),
                "elapsed_draft_s": round(t_draft, 1),
                "elapsed_surgical_s": round(surg["elapsed_s"], 1),
                "elapsed_s": round(total_elapsed, 1),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"  [{i}/{len(todo)}] {slug}: {row['source_words']}w -> draft={row['draft_words']}w "
                f"-> surg={row['output_words']}w (rewrites={surg['n_rewrites_per_iter']}) "
                f"draft={t_draft:.1f}s surg={surg['elapsed_s']:.1f}s",
                file=sys.stderr, flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--language-model", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--prompt", default="simple", choices=tuple(PROMPTS))
    p.add_argument("--beam-size", type=int, default=4)
    p.add_argument("--max-length", type=int, default=800)
    # Draft (gaze-gated beam search) knobs
    p.add_argument("--w-fprt", type=float, default=-2.0)
    p.add_argument("--w-rr", type=float, default=0.0)
    p.add_argument("--entropy-threshold", type=float, default=2.0)
    # Surgical knobs
    p.add_argument("--top-frac", type=float, default=0.20,
                   help="Fraction of sentences to rewrite per iteration.")
    p.add_argument("--floor-k", type=int, default=2,
                   help="Minimum sentences to rewrite per iter (overridden if below min-rr).")
    p.add_argument("--cap-k", type=int, default=5,
                   help="Maximum sentences to rewrite per iter.")
    p.add_argument("--min-rr", type=float, default=0.15,
                   help="Sentences must exceed this mean-per-token predicted RR to be rewritten. "
                        "EMTeC-calibrated default 0.15; tighter values (>=0.25) mostly no-op.")
    p.add_argument("--max-iters", type=int, default=1,
                   help="Maximum surgical rewrite passes.")
    p.add_argument("--mode", default="single", choices=("single", "window"),
                   help="single: rewrite each picked sentence by itself. "
                        "window: rewrite a context window around each pick, "
                        "letting the LM split/merge sentences across boundaries.")
    p.add_argument("--guard-threshold", type=float, default=None,
                   help="If set, keep a rewritten window only when its BERTScore F1 "
                        "(rescaled) against the draft window it replaced is >= this "
                        "value; otherwise revert to the draft window. Default: no guard.")
    p.add_argument("--window-radius", type=int, default=1,
                   help="Window mode only: how many neighbouring sentences "
                        "to include around each picked target.")
    # I/O
    p.add_argument("--slugs", nargs="+")
    p.add_argument("--slugs-file")
    p.add_argument("--gpu", default="0")
    p.add_argument("--art-dir", default=str(DEFAULT_ART_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
