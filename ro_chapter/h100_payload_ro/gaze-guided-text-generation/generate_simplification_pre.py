"""Pre-surgical chained simplification (Variant A).

Reverse of generate_simplification_surgical.py:
  Phase 1 (surgical on SOURCE) : score each sentence of the v0 article by
                                 predicted RR; rewrite the worst ones in
                                 place. Produces a "pre-cleaned source".
  Phase 2 (LM rewrite)         : feed the pre-cleaned source to Llama with
                                 a minimal "Simplify this article:" prompt,
                                 using gated-FPRT beam search.

Hypothesis: by removing the worst comprehension landmines BEFORE the LM
sees the article, Phase 2 has an easier job and the final output is
genuinely simpler -- without the cost of letting the LM aggressively
compress (which strips facts).

Output schema mirrors the post-surgical driver, plus a "pre_source_text"
field that captures what Phase 2 actually saw.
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
    "minimal": dedent("""\
        Simplifică acest articol. Afișează doar articolul rescris — fără preambul, fără titlu, fără comentarii.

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
               mode: str, window_radius: int, prompt: str) -> str:
    def fmt(x):
        return f"{x:g}".replace("-", "m")
    mode_tag = mode if mode == "single" else f"{mode}{window_radius}"
    return (
        f"pre-{mode_tag}-tf{fmt(top_frac)}-fk{fmt(floor_k)}-ck{fmt(cap_k)}-mr{fmt(min_rr)}-it{fmt(max_iters)}_"
        f"phase2_{prompt}-wf{fmt(wf)}-wr{fmt(wr)}-gate{fmt(gate)}"
    )


def run(args):
    device = resolve_device(args.gpu)
    tokenizer, lm, scorer = load_models(args.language_model, device)
    searcher = EntropyGatedBeamSearch(lm, tokenizer, scorer)
    rewriter = SurgicalRewriter(lm, tokenizer, scorer)

    art_dir = Path(args.art_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_template = PROMPTS[args.prompt]
    slugs = load_slugs(args)

    tag = config_tag(
        args.w_fprt, args.w_rr, args.entropy_threshold,
        args.top_frac, args.floor_k, args.cap_k,
        args.min_rr, args.max_iters,
        args.mode, args.window_radius, args.prompt,
    )
    out_path = out_dir / f"llama3b-presurgical-{tag}-beam{args.beam_size}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["slug"])
    todo = [s for s in slugs if s not in done]
    print(
        f"[run] {out_path.name}\n"
        f"      Phase 1 (surgical on source): mode={args.mode} "
        f"window_radius={args.window_radius} top_frac={args.top_frac} "
        f"floor={args.floor_k} cap={args.cap_k} min_rr={args.min_rr} "
        f"max_iters={args.max_iters}\n"
        f"      Phase 2 (LM rewrite): prompt={args.prompt} wf={args.w_fprt} "
        f"wr={args.w_rr} gate={args.entropy_threshold}\n"
        f"      {len(todo)} todo / {len(done)} done / {len(slugs)} total",
        file=sys.stderr, flush=True,
    )

    with out_path.open("a", encoding="utf-8") as f:
        for i, slug in enumerate(todo, 1):
            src = read_article(art_dir, slug)

            # Phase 1: surgical rewrite on the source.
            t_p1 = time.time()
            pre = rewriter.rewrite(
                src,
                top_frac=args.top_frac,
                floor_k=args.floor_k,
                cap_k=args.cap_k,
                min_rr=args.min_rr,
                max_iters=args.max_iters,
                mode=args.mode,
                window_radius=args.window_radius,
                verbose=args.verbose,
            )
            elapsed_p1 = time.time() - t_p1
            pre_source = pre["text"]

            # Phase 2: minimal-prompt LM rewrite with gated FPRT.
            input_text = build_input_text(tokenizer, prompt_template, pre_source)
            t_p2 = time.time()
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
            elapsed_p2 = time.time() - t_p2

            row = {
                "slug": slug,
                "prompt": args.prompt,
                # Phase 2 (LM rewrite) config
                "gaze_weight": args.w_fprt,
                "w_fprt": args.w_fprt, "w_rr": args.w_rr,
                "entropy_threshold": args.entropy_threshold,
                # Phase 1 (pre-surgical) config
                "mode": args.mode, "window_radius": args.window_radius,
                "top_frac": args.top_frac, "floor_k": args.floor_k, "cap_k": args.cap_k,
                "min_rr": args.min_rr, "max_iters": args.max_iters,
                # texts
                "input_text": input_text,
                "pre_source_text": pre_source,
                "output_text": draft["text"],
                # Phase 2 stats
                "token_score": draft["token_score"],
                "fprt_score": draft["fprt_score"],
                "rr_score": draft["rr_score"],
                "n_steps": draft["n_steps"],
                "n_gated": draft["n_gated"],
                "gate_rate": draft["gate_rate"],
                "mean_entropy": draft["mean_entropy"],
                # Phase 1 stats
                "n_sentences": pre["n_sentences"],
                "n_rewrites_per_iter": pre["n_rewrites_per_iter"],
                "max_rr_per_iter": pre["max_rr_per_iter"],
                "mean_rr_per_iter": pre["mean_rr_per_iter"],
                # sizes + timing
                "source_chars": len(src),
                "source_words": len(src.split()),
                "pre_source_words": len(pre_source.split()),
                "output_words": len(draft["text"].split()),
                "output_chars": len(draft["text"]),
                "elapsed_presurgical_s": round(elapsed_p1, 1),
                "elapsed_phase2_s": round(elapsed_p2, 1),
                "elapsed_s": round(elapsed_p1 + elapsed_p2, 1),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"  [{i}/{len(todo)}] {slug}: src={row['source_words']}w -> "
                f"pre={row['pre_source_words']}w (rewrites={pre['n_rewrites_per_iter']}) "
                f"-> out={row['output_words']}w  p1={elapsed_p1:.1f}s p2={elapsed_p2:.1f}s",
                file=sys.stderr, flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--language-model", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--prompt", default="minimal", choices=tuple(PROMPTS),
                   help="LM prompt for Phase 2. 'minimal' is what this driver is designed for.")
    p.add_argument("--beam-size", type=int, default=4)
    p.add_argument("--max-length", type=int, default=800)
    # Phase 2 (LM rewrite) knobs
    p.add_argument("--w-fprt", type=float, default=-2.0)
    p.add_argument("--w-rr", type=float, default=0.0)
    p.add_argument("--entropy-threshold", type=float, default=2.0)
    # Phase 1 (pre-surgical) knobs
    p.add_argument("--top-frac", type=float, default=0.20)
    p.add_argument("--floor-k", type=int, default=2)
    p.add_argument("--cap-k", type=int, default=8,
                   help="Larger cap than post-surgical: source articles are ~30 sentences, "
                        "so cap=5 would touch <20%%. cap=8 lets Phase 1 actually clean the source.")
    p.add_argument("--min-rr", type=float, default=0.15)
    p.add_argument("--max-iters", type=int, default=1)
    p.add_argument("--mode", default="window", choices=("single", "window"))
    p.add_argument("--window-radius", type=int, default=1)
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
