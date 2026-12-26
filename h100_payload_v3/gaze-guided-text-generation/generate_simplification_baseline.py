"""Entropy-gated gaze-guided simplification on Newsela articles (baseline arm).

Runs Llama-3.2-3B-Instruct with GazeScorer (paper FPRT + our RR) under
EntropyGatedBeamSearch. Used for arm A of run_on_h100.sh with config
0,0,0 (= plain LM, no gaze influence); the same CLI can sweep other
(w_fprt, w_rr, entropy_threshold) triples for ablations.

Output filename convention:
    llama3b-{prompt}-baseline-wf{wf}-wr{wr}-gate{gate}-beam{beam}.jsonl

Each line:
    {slug, prompt, w_fprt, w_rr, entropy_threshold,
     input_text, output_text, token_score, fprt_score, rr_score,
     n_steps, n_gated, gate_rate, mean_entropy,
     source_chars, source_words, output_chars, output_words, elapsed_s}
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

REPO = Path(__file__).resolve().parent
DEFAULT_ART_DIR = REPO.parent / "newsela_sources"
DEFAULT_OUT_DIR = REPO / "stories" / "output-simplification"
FPRT_CKPT = REPO / "models" / "trf_gaze_model.pt"
RR_CKPT = REPO / "models" / "rr_only.pt"

PROMPTS = {
    "simple": dedent("""\
        Rewrite the article below in simpler English. Output only the rewritten article — no preamble, no title, no commentary.

        ARTICLE:
        \"\"\"
        {article}
        \"\"\"
        """),
    "newsela": dedent("""\
        You are an editor at Newsela. You rewrite real news articles so a young child (around 7-9 years old) can read them on their own. Your job is to produce a shorter, simpler version of the article below — still a real news article, same story, same angle, but genuinely easier and shorter.

        A Newsela "easy" version is roughly HALF the length of the original. Aim for that. Do not rephrase line-by-line — actively cut.

        What to cut:
        - Background context, history, and "why this matters" passages that aren't essential to the main event.
        - Secondary sources, extra examples, and quotes from people other than the main one or two figures.
        - Asides, parentheticals, and explanatory clauses that a child wouldn't need.
        - Repetition: if a fact appears twice, say it once.

        What to keep:
        - The lead: who, what, where, when.
        - Every named entity (people, places, organizations), dates, and numbers in the parts you keep.
        - At least one direct quotation from the main subject, lightly edited if it contains jargon.
        - The central angle of the story — don't change what the article is about.

        How to write:
        - Use short sentences. One idea per sentence. Aim for 12 words or fewer most of the time.
        - Use everyday words. Replace any word a 7-year-old wouldn't know.
        - Use simple subject-verb-object structures. Avoid embedded clauses, semicolons, and complex punctuation.
        - Keep it as flowing news prose with short paragraphs. No bullet points, headers, or summaries.

        Output ONLY the rewritten article. No preamble, no commentary, no meta-text.

        ARTICLE:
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
    print(f"[setup] loading gaze scorer (fprt={FPRT_CKPT.name}, rr={RR_CKPT.name})",
          file=sys.stderr, flush=True)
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
    return (art_dir / f"{slug}.en.0.txt").read_text(encoding="utf-8").strip()


def parse_config(s: str) -> tuple[float, float, float]:
    parts = s.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"config must be 'w_fprt,w_rr,entropy_threshold'; got {s!r}")
    return float(parts[0]), float(parts[1]), float(parts[2])


def config_tag(wf: float, wr: float, gate: float) -> str:
    def fmt(x: float) -> str:
        s = f"{x:g}"
        return s.replace("-", "m")
    return f"wf{fmt(wf)}-wr{fmt(wr)}-gate{fmt(gate)}"


def run(args):
    device = resolve_device(args.gpu)
    tokenizer, lm, scorer = load_models(args.language_model, device)
    searcher = EntropyGatedBeamSearch(lm, tokenizer, scorer)

    art_dir = Path(args.art_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_template = PROMPTS[args.prompt]
    slugs = load_slugs(args)
    raw_configs = args.configs or ["0,0,0", "-2,0,0", "-2,-2,0", "-2,-2,2.0"]
    configs = [parse_config(c) for c in raw_configs]

    for wf, wr, gate in configs:
        tag = config_tag(wf, wr, gate)
        out_path = out_dir / f"llama3b-{args.prompt}-baseline-{tag}-beam{args.beam_size}.jsonl"
        done = set()
        if out_path.exists():
            for line in out_path.read_text().splitlines():
                if line.strip():
                    done.add(json.loads(line)["slug"])
        todo = [s for s in slugs if s not in done]
        print(
            f"[run] config wf={wf} wr={wr} gate={gate} → {out_path.name} "
            f"({len(todo)} todo / {len(done)} done / {len(slugs)} total)",
            file=sys.stderr, flush=True,
        )
        with out_path.open("a", encoding="utf-8") as f:
            for i, slug in enumerate(todo, 1):
                src = read_article(art_dir, slug)
                input_text = build_input_text(tokenizer, prompt_template, src)
                t0 = time.time()
                res = searcher.generate(
                    input_text,
                    beam_size=args.beam_size,
                    max_length=args.max_length,
                    w_fprt=wf,
                    w_rr=wr,
                    entropy_threshold=gate,
                    ignore_prompt=True,
                    verbose=args.verbose,
                )
                elapsed = time.time() - t0
                row = {
                    "slug": slug,
                    "prompt": args.prompt,
                    # mirror the original schema so score_smoke.py works:
                    "gaze_weight": wf,  # paper-style single weight slot
                    "w_fprt": wf, "w_rr": wr, "entropy_threshold": gate,
                    "input_text": input_text,
                    "output_text": res["text"],
                    "token_score": res["token_score"],
                    "gaze_score": res["fprt_score"],  # back-compat field
                    "fprt_score": res["fprt_score"],
                    "rr_score": res["rr_score"],
                    "n_steps": res["n_steps"],
                    "n_gated": res["n_gated"],
                    "gate_rate": res["gate_rate"],
                    "mean_entropy": res["mean_entropy"],
                    "source_chars": len(src),
                    "source_words": len(src.split()),
                    "output_chars": len(res["text"]),
                    "output_words": len(res["text"].split()),
                    "elapsed_s": round(elapsed, 1),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(
                    f"  [{i}/{len(todo)}] {slug}: "
                    f"{row['source_words']}w → {row['output_words']}w "
                    f"gate={res['gate_rate']:.2f} in {elapsed:.1f}s",
                    file=sys.stderr, flush=True,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--language-model", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--prompt", default="simple", choices=tuple(PROMPTS))
    p.add_argument("--configs", action="append", default=None,
                   help="Config as 'w_fprt,w_rr,entropy_threshold'. Repeat the flag to sweep multiple configs. entropy_threshold=0 disables the gate.")
    p.add_argument("--beam-size", type=int, default=4)
    p.add_argument("--max-length", type=int, default=800)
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
