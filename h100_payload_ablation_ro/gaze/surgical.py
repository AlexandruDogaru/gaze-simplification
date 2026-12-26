"""Surgical RR-guided sentence rewriting.

Given a draft article + the RR scorer + an LM, this module:
  1. splits the draft into sentences,
  2. scores each sentence by aggregating per-word predicted RR,
  3. picks the worst sentences (top-K by RR fraction, capped, with a
     minimum-RR threshold so easy articles aren't disturbed),
  4. asks the LM to rewrite either each picked sentence individually
     (single mode, with surrounding context as background) or a contiguous
     window around each pick (window mode, no context -- small Llama
     tended to rewrite the context and emit preambles),
  5. splices the rewrites back into the article,
  6. optionally repeats for up to --max-iters passes.

This is meant to complement, not replace, the gaze-guided beam search:
the draft is produced by FPRT+entropy-gated decoding (lexical pass),
and this module then targets the sentences whose predicted regression
behavior remains high (structural/discourse pass).
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from textwrap import dedent

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from .gaze_score import GazeScorer

# Naive sentence splitter. Enough for the simplification domain; the boundary
# cases (Mr., U.S.) cost us at most an extra micro-sentence. We deliberately
# don't pull in NLTK/spaCy here to keep the H100 image small.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    return sents


def join_sentences(sents: list[str]) -> str:
    return " ".join(s.strip() for s in sents if s.strip())


# Rewrite prompts are indexed by mode:
#   mode "single" -> one sentence at a time.
#   mode "window" -> a passage of N sentences, may split/merge.
PROMPTS: dict[str, str] = {
    "single": dedent("""\
        Rescrie această singură propoziție astfel încât să fie mai ușor de citit pentru un copil mic
        (între 7 și 9 ani). Păstrează același sens. Afișează doar
        propoziția rescrisă, nimic altceva.

        Context înconjurător (doar ca referință, NU îl rescrie):
        \"\"\"
        {context}
        \"\"\"

        Propoziție de rescris:
        \"\"\"
        {sentence}
        \"\"\"
        """),
    "window": dedent("""\
        Rescrie pasajul de mai jos astfel încât să fie mai ușor de citit pentru un copil mic
        (între 7 și 9 ani). Poți împărți propozițiile lungi în propoziții mai scurte,
        sau poți îmbina propozițiile scurte dacă ajută. Păstrează toate faptele la fel.
        Afișează doar pasajul rescris, nimic altceva.

        Pasaj de rescris:
        \"\"\"
        {passage}
        \"\"\"
        """),
}


@dataclass
class SurgicalStats:
    n_sentences: int = 0
    n_rewrites_per_iter: list[int] = field(default_factory=list)
    rr_per_iter: list[list[float]] = field(default_factory=list)
    elapsed_s: float = 0.0
    # Fidelity guard (only populated when guard_threshold is set):
    n_windows_total: int = 0       # windows the LM actually rewrote
    n_windows_reverted: int = 0    # reverted because BERTScore < threshold
    guard_scores: list[float] = field(default_factory=list)  # one per rewritten window


class SurgicalRewriter:
    """One-shot surgical rewriter. Stateless across articles."""

    def __init__(
        self,
        lm: PreTrainedModel,
        lm_tokenizer: PreTrainedTokenizer,
        scorer: GazeScorer,
        *,
        guard_threshold: float | None = None,
    ):
        self.lm = lm
        self.tok = lm_tokenizer
        self.scorer = scorer
        # Fidelity guard: if set, a rewritten window is kept only when its
        # BERTScore F1 against the *draft* window it replaced is >= threshold;
        # otherwise the original draft window is restored. Catches the small
        # LM distorting its own text during a rewrite (e.g. dropping a named
        # entity). None = no guard (original surgical behavior).
        self.guard_threshold = guard_threshold
        self._bertscorer = None  # lazy: built on first use, reused across articles

    def _guard_keep(self, original_window: list[str], rewritten: list[str]) -> tuple[bool, float]:
        """Return (keep_rewrite, bertscore_f1). keep=True when faithful enough."""
        if self.guard_threshold is None:
            return True, float("nan")
        cand = join_sentences(rewritten).strip()
        ref = join_sentences(original_window).strip()
        if not cand:
            return False, 0.0  # empty rewrite -> revert to draft
        if self._bertscorer is None:
            from bert_score import BERTScorer
            device = getattr(self.lm, "device", None)
            self._bertscorer = BERTScorer(
                lang="en", rescale_with_baseline=True,
                device=str(device) if device is not None else None,
            )
        _, _, f1 = self._bertscorer.score([cand], [ref])
        score = float(f1[0])
        return score >= self.guard_threshold, score

    @torch.no_grad()
    def score_sentences(self, sents: list[str]) -> list[float]:
        """Per-sentence aggregate RR score.

        We compute the RR score of each sentence in isolation, then divide
        by its (subword) token count. This is "predicted mean-per-token RR
        probability" -- a normalized signal so long sentences don't always
        win. Cheap because we batch them through the gaze model in one
        forward pass.
        """
        if not sents:
            return []
        _, rr_sums = self.scorer.score(sents)
        # Tokenize once more to get per-sentence token counts for normalization.
        enc = self.scorer.tokenizer(
            [re.sub(r"\s+", " ", s).strip() for s in sents],
            padding=True, truncation=True, return_tensors="pt",
        )
        lengths = enc["attention_mask"].sum(dim=1).clamp(min=1)
        return (rr_sums.cpu() / lengths.cpu()).tolist()

    def _pick_targets(
        self,
        sents: list[str],
        rr_scores: list[float],
        *,
        top_frac: float,
        floor_k: int,
        cap_k: int,
        min_rr: float,
    ) -> list[int]:
        """Indices of sentences to rewrite, sorted by RR score (worst first)."""
        if not sents:
            return []
        # Rank sentences by RR descending. Filter out those below the floor.
        ranked = [i for i in sorted(range(len(sents)), key=lambda i: -rr_scores[i])
                  if rr_scores[i] >= min_rr]
        if not ranked:
            return []
        # Take top fraction, clamp to [floor, cap].
        n_target = max(floor_k, min(cap_k, int(round(top_frac * len(sents)))))
        return ranked[:n_target]

    def _build_rewrite_prompt(
        self, sents: list[str], idx: int, context_radius: int = 1,
    ) -> str:
        before = sents[max(0, idx - context_radius):idx]
        after = sents[idx + 1: idx + 1 + context_radius]
        context = join_sentences(before + ["[...]"] + after) if (before or after) else "(no context)"
        msg = PROMPTS["single"].format(context=context, sentence=sents[idx])
        return self.tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            add_generation_prompt=True,
            tokenize=False,
        )

    def _build_window_prompt(self, sents: list[str], start: int, end: int) -> str:
        """Prompt to rewrite a contiguous window [start, end) and re-split.

        The "passage" is the whole window joined together. We deliberately
        do NOT pass surrounding context here: small Llama tends to rewrite
        the context too and emit preambles like "Here's a rewritten ...".
        """
        passage = join_sentences(sents[start:end])
        msg = PROMPTS["window"].format(passage=passage)
        return self.tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            add_generation_prompt=True,
            tokenize=False,
        )

    @staticmethod
    def _merge_target_windows(
        targets: list[int], radius: int, n_total: int
    ) -> list[tuple[int, int]]:
        """Expand each target into [i-radius, i+radius+1) and merge overlaps.

        Returns a list of non-overlapping [start, end) ranges, in order.
        """
        if not targets:
            return []
        ranges = sorted(
            (max(0, i - radius), min(n_total, i + radius + 1)) for i in targets
        )
        merged = [ranges[0]]
        for s, e in ranges[1:]:
            ms, me = merged[-1]
            if s <= me:
                merged[-1] = (ms, max(me, e))
            else:
                merged.append((s, e))
        return merged

    # Llama-3.2-3B tends to start window rewrites with a preamble like
    # "Here's a rewritten version of the passage for a 7-9 year old:".
    # Strip up to a few of these greedily.
    _META_PREFIXES = re.compile(
        r"^\s*(here'?s?\s+(a\s+)?(rewritten|simpler|simplified)[^\n:]*:"
        r"|rewritten\s+(version|passage)[^\n:]*:"
        r"|simpler\s+version[^\n:]*:"
        r"|sure[,!][^\n]*\n"
        r"|of\s+course[^\n]*\n)",
        re.IGNORECASE,
    )

    @classmethod
    def _strip_meta(cls, text: str) -> str:
        for _ in range(3):
            new = cls._META_PREFIXES.sub("", text).lstrip(" \n\t:")
            if new == text:
                break
            text = new
        return text

    @torch.no_grad()
    def _llm_rewrite(self, prompt_text: str, *, max_new_tokens: int = 80) -> str:
        enc = self.tok(prompt_text, return_tensors="pt").to(self.lm.device)
        prompt_len = enc["input_ids"].size(1)
        out = self.lm.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tok.eos_token_id,
        )
        new_ids = out[0, prompt_len:]
        text = self.tok.decode(new_ids, skip_special_tokens=True).strip()
        text = self._strip_meta(text)
        text = text.strip('"').strip("'").strip()
        text = re.sub(r"^[-*•]\s*", "", text)
        return text

    def _rewrite_window(self, sents: list[str], start: int, end: int) -> list[str]:
        """Rewrite a window [start, end) and re-split into sentences.

        Falls back to the original sentences if the model returns nothing,
        or a rewrite suspiciously short relative to the original (a signal
        the model dropped facts or got cut off).
        """
        prompt_text = self._build_window_prompt(sents, start, end)
        original_len = sum(len(s) for s in sents[start:end])
        max_new = max(200, original_len * 2)
        text = self._llm_rewrite(prompt_text, max_new_tokens=max_new)
        if not text.strip() or len(text) < 0.2 * original_len:
            return sents[start:end]
        new_sents = split_sentences(text)
        if not new_sents:
            return sents[start:end]
        return new_sents

    def rewrite(
        self,
        draft: str,
        *,
        top_frac: float = 0.20,
        floor_k: int = 2,
        cap_k: int = 5,
        min_rr: float = 0.15,
        max_iters: int = 1,
        mode: str = "single",          # "single" or "window"
        window_radius: int = 1,
        verbose: bool = False,
    ) -> dict:
        """Surgically rewrite the draft.

        mode='single' : rewrite each picked sentence on its own.
        mode='window' : expand each picked sentence into a +/- radius window,
                         merge overlapping windows, and ask the LM to rewrite
                         each merged passage as a whole. This lets the model
                         split/merge sentences across boundaries.
        """
        import time
        t0 = time.time()
        sents = split_sentences(draft)
        stats = SurgicalStats(n_sentences=len(sents))

        for it in range(max_iters):
            rr_scores = self.score_sentences(sents)
            stats.rr_per_iter.append(list(rr_scores))
            targets = self._pick_targets(
                sents, rr_scores,
                top_frac=top_frac, floor_k=floor_k, cap_k=cap_k, min_rr=min_rr,
            )
            stats.n_rewrites_per_iter.append(len(targets))
            if not targets:
                if verbose:
                    print(
                        f"[surgical iter {it+1}] no targets "
                        f"(max RR={max(rr_scores) if rr_scores else 0:.3f}); stopping",
                        file=sys.stderr,
                    )
                break
            if verbose:
                print(
                    f"[surgical iter {it+1}] mode={mode} targets={targets} "
                    f"max_rr={max(rr_scores):.3f}",
                    file=sys.stderr,
                )

            if mode == "single":
                new_sents = list(sents)
                for idx in targets:
                    prompt_text = self._build_rewrite_prompt(sents, idx)
                    rewrite = self._llm_rewrite(prompt_text)
                    if rewrite:
                        new_sents[idx] = rewrite
                        if verbose:
                            print(
                                f"  s{idx} (rr={rr_scores[idx]:.3f}): "
                                f"{sents[idx][:60]!r} -> {rewrite[:60]!r}",
                                file=sys.stderr,
                            )
                sents = new_sents
            elif mode == "window":
                windows = self._merge_target_windows(targets, window_radius, len(sents))
                # Right-to-left so length-changing replacements don't shift
                # windows we haven't processed yet.
                new_sents = list(sents)
                for start, end in reversed(windows):
                    original_window = new_sents[start:end]
                    rewritten = self._rewrite_window(new_sents, start, end)
                    # _rewrite_window returns the original window verbatim when the
                    # LM produced nothing usable; that's a no-op, not a guarded edit.
                    is_real_edit = rewritten != original_window
                    if is_real_edit and self.guard_threshold is not None:
                        stats.n_windows_total += 1
                        keep, score = self._guard_keep(original_window, rewritten)
                        stats.guard_scores.append(score)
                        if not keep:
                            rewritten = original_window  # revert: fidelity too low
                            stats.n_windows_reverted += 1
                        if verbose:
                            print(
                                f"  guard win[{start}:{end}] bertscore={score:.3f} "
                                f"-> {'KEEP' if keep else 'REVERT'}",
                                file=sys.stderr,
                            )
                    if verbose:
                        before_preview = " | ".join(s[:40] for s in original_window)
                        after_preview = " | ".join(s[:40] for s in rewritten)
                        print(
                            f"  win[{start}:{end}] -> {len(rewritten)} sents "
                            f"({before_preview!r} -> {after_preview!r})",
                            file=sys.stderr,
                        )
                    new_sents = new_sents[:start] + rewritten + new_sents[end:]
                sents = new_sents
            else:
                raise ValueError(f"Unknown surgical mode: {mode!r}")

        stats.elapsed_s = time.time() - t0
        return {
            "text": join_sentences(sents),
            "n_sentences": stats.n_sentences,
            "n_rewrites_per_iter": stats.n_rewrites_per_iter,
            "max_rr_per_iter": [max(rrs) if rrs else 0.0 for rrs in stats.rr_per_iter],
            "mean_rr_per_iter": [sum(rrs) / len(rrs) if rrs else 0.0 for rrs in stats.rr_per_iter],
            "elapsed_s": stats.elapsed_s,
            "guard_threshold": self.guard_threshold,
            "n_windows_total": stats.n_windows_total,
            "n_windows_reverted": stats.n_windows_reverted,
            "guard_scores": stats.guard_scores,
        }
