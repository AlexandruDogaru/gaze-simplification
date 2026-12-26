"""
Entropy-gated gaze-guided beam search.

At each step:
  1. Get LM next-token distribution.
  2. If next-token entropy < entropy_threshold, skip the gaze model:
     advance every beam by its argmax token at full token score, no gaze
     re-ranking. (Cheap path for easy tokens like "the".)
  3. Otherwise, take top-k LM candidates per beam, score each candidate's
     full text with FPRT and RR heads, re-rank by
        token_logprob + w_fprt * fprt_score + w_rr * rr_score
     and keep top-k beams. (Expensive path for decision points.)

We track stats: how many steps used the gate vs. the full path.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from .gaze_score import GazeScorer


@dataclass
class GenStats:
    n_steps: int = 0
    n_gated: int = 0  # steps where gaze was skipped (low LM entropy)
    n_full: int = 0   # steps where gaze ran
    entropies: list[float] = field(default_factory=list)


class EntropyGatedBeamSearch:
    def __init__(
        self,
        language_model: PreTrainedModel,
        language_model_tokenizer: PreTrainedTokenizer,
        scorer: GazeScorer,
    ):
        self.lm = language_model
        self.tok = language_model_tokenizer
        self.scorer = scorer
        self.eos_token_id = language_model_tokenizer.eos_token_id

    @torch.no_grad()
    def generate(
        self,
        input_text: str,
        *,
        beam_size: int = 8,
        max_length: int = 200,
        w_fprt: float = 0.0,
        w_rr: float = 0.0,
        entropy_threshold: float = 0.0,  # 0 = never gate (always run gaze)
        ignore_prompt: bool = True,
        verbose: bool = False,
    ) -> dict:
        self.lm.eval()
        device = self.lm.device

        beam_ids = self.tok(input_text, return_tensors="pt")["input_ids"].to(device)
        prompt_len = beam_ids.size(1) if ignore_prompt else 0

        beam_token_score = torch.zeros(1, device=device)
        beam_fprt_score = torch.zeros(1, device=device)
        beam_rr_score = torch.zeros(1, device=device)
        beam_done = torch.zeros(1, dtype=torch.bool, device=device)
        stats = GenStats()

        for step in range(max_length):
            out = self.lm(beam_ids)
            logits = out.logits[:, -1]
            logprobs = logits.log_softmax(-1)

            # Force EOS continuation for finished beams.
            logprobs[beam_done] = -math.inf
            logprobs[beam_done, self.eos_token_id] = 0

            # LM next-token entropy for the *best* (top) beam: gate decision.
            probs0 = logprobs[0].exp()
            ent = -(probs0 * logprobs[0].clamp(min=-1e9)).sum().item()
            stats.entropies.append(ent)
            stats.n_steps += 1

            # Pre-compute argmax to use it for the EOS-guard check below.
            next_logprobs, next_ids = logprobs.max(dim=-1, keepdim=True)
            top_argmax_is_eos = bool((next_ids[0].squeeze(-1) == self.eos_token_id).item())

            # Never gate when the top beam's argmax is EOS -- a low-entropy EOS
            # would otherwise cause us to terminate without consulting gaze.
            gate = (
                entropy_threshold > 0
                and ent < entropy_threshold
                and not top_argmax_is_eos
            )
            if gate:
                stats.n_gated += 1
                # Argmax per beam, no gaze re-ranking.
                beam_ids = torch.cat([beam_ids, next_ids], dim=-1)
                beam_token_score = beam_token_score + next_logprobs.squeeze(-1)
                # Update done mask
                beam_done = beam_done | (next_ids.squeeze(-1) == self.eos_token_id)
            else:
                stats.n_full += 1
                # Standard expand-and-rerank step.
                topk_lp, topk_ids = torch.topk(logprobs, beam_size, dim=-1)
                cand_ids = torch.cat(
                    [beam_ids.repeat_interleave(beam_size, dim=0), topk_ids.view(-1, 1)],
                    dim=-1,
                )
                cand_token_score = (
                    beam_token_score.repeat_interleave(beam_size) + topk_lp.view(-1)
                )
                cand_done = beam_done.repeat_interleave(beam_size)
                cand_done = cand_done | (cand_ids[:, -1] == self.eos_token_id)

                if w_fprt == 0.0 and w_rr == 0.0:
                    # No gaze influence (e.g. arms A/C): the gaze terms would be
                    # multiplied by 0 and discarded, so the per-token decode +
                    # RoGPT2 forward pass in self.scorer.score() is pure wasted
                    # compute. Skip it and rank by the LM token score alone --
                    # the selected beams are IDENTICAL to running the scorer and
                    # weighting it by 0. fprt_score/rr_score stay 0.0 in the
                    # output (honest: gaze was not used). This is the dominant
                    # speedup for the gaze-off arms (~2-3x: they had gate_rate=0
                    # so previously scored every token).
                    cand_total = cand_token_score
                    _, top_idx = torch.topk(cand_total, beam_size)
                    beam_ids = cand_ids[top_idx]
                    beam_token_score = cand_token_score[top_idx]
                else:
                    cand_texts = self.tok.batch_decode(
                        cand_ids[:, prompt_len:], skip_special_tokens=True
                    )
                    fprt_scores, rr_scores = self.scorer.score(cand_texts)
                    cand_total = (
                        cand_token_score
                        + w_fprt * fprt_scores.to(device)
                        + w_rr * rr_scores.to(device)
                    )
                    _, top_idx = torch.topk(cand_total, beam_size)
                    beam_ids = cand_ids[top_idx]
                    beam_token_score = cand_token_score[top_idx]
                    beam_fprt_score = fprt_scores[top_idx].to(device)
                    beam_rr_score = rr_scores[top_idx].to(device)
                beam_done = cand_done[top_idx]

            if verbose:
                preview = self.tok.decode(beam_ids[0, prompt_len:], skip_special_tokens=True)
                marker = "G" if gate else "F"
                print(f"[{step:3d} {marker} ent={ent:.2f}] {preview[-80:]!r}", file=sys.stderr, flush=True)

            if beam_done[0]:
                break

        best_text = self.tok.decode(beam_ids[0, prompt_len:], skip_special_tokens=True)
        return {
            "text": best_text,
            "token_score": float(beam_token_score[0].item()),
            "fprt_score": float(beam_fprt_score[0].item()),
            "rr_score": float(beam_rr_score[0].item()),
            "n_steps": stats.n_steps,
            "n_gated": stats.n_gated,
            "n_full": stats.n_full,
            "gate_rate": stats.n_gated / max(stats.n_steps, 1),
            "mean_entropy": sum(stats.entropies) / max(len(stats.entropies), 1),
        }
