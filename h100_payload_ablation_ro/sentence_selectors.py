"""Sentence-selection strategies for the matched-budget localization ablation.

Reviewers asked whether the gains of RR-guided selective rewriting come from
the *gaze signal* or merely from rewriting ~20% of sentences a second time.
This module supplies interchangeable sentence rankers so every arm can share
one draft, one rewrite prompt, and one sentence budget -- only the ranking
criterion changes.

Every selector maps a list of sentences to a list of floats, "higher = more
in need of rewriting", so `_pick_targets` can rank descending in all cases.
Selectors that are natively "lower = harder" (word frequency) are negated
here rather than special-cased downstream.

The RR selector reproduces `SurgicalRewriter.score_sentences` exactly; it is
re-implemented here only so all arms travel through identical code paths.
"""
from __future__ import annotations

import random
import re

import torch

# Romanian diacritics (with both the correct comma-below forms and the
# cedilla forms that older text uses) must count as word characters.
_WORD = re.compile(r"[A-Za-zĂÂÎȘȚăâîșțŞŢşţ']+")

# Selectors whose scores are compared against --min-rr. The floor is
# calibrated on the RR scale (EMTeC-derived, default 0.15) and is meaningless
# for the other scales, so it is applied to gaze selectors only. Every arm
# still rewrites the same NUMBER of sentences; see pick_targets().
_RR_SCALE = {"rr"}


def _words(sent: str) -> list[str]:
    return _WORD.findall(sent)


def _syllables(word: str) -> int:
    """Vowel-group heuristic, matching score_fkgl.py so numbers stay comparable."""
    word = word.lower()
    groups = re.findall(r"[aeiouyăâîàáéíóú]+", word)
    n = len(groups)
    if word.endswith("e") and n > 1:
        n -= 1
    return max(n, 1)


def _fkgl(sent: str) -> float:
    w = _words(sent)
    if not w:
        return 0.0
    # Single sentence => words/sentences is simply len(w).
    return 0.39 * len(w) + 11.8 * (sum(_syllables(x) for x in w) / len(w)) - 15.59


class SentenceSelector:
    """Ranks sentences by how much they need rewriting (higher = worse)."""

    name = "base"
    uses_min_rr = False

    def score(self, sents: list[str]) -> list[float]:
        raise NotImplementedError


class RandomSelector(SentenceSelector):
    """Control for 'any second pass helps'.

    Seeded per *slug* rather than per position, so the same article draws the
    same sentences whether the run is resumed, reordered, or restricted to a
    pilot subset.
    """

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._doc_key = ""

    def new_document(self, key: str = "") -> None:
        self._doc_key = key

    def score(self, sents: list[str]) -> list[float]:
        rng = random.Random(f"{self.seed}:{self._doc_key}")
        return [rng.random() for _ in sents]


class LengthSelector(SentenceSelector):
    """Longest sentence first -- the cheapest plausible difficulty proxy."""

    name = "length"

    def score(self, sents: list[str]) -> list[float]:
        return [float(len(s.split())) for s in sents]


class FKGLSelector(SentenceSelector):
    """Per-sentence Flesch-Kincaid grade level."""

    name = "fkgl"

    def score(self, sents: list[str]) -> list[float]:
        return [_fkgl(s) for s in sents]


class FrequencySelector(SentenceSelector):
    """Mean Zipf word frequency, negated so rare-word sentences rank first.

    Out-of-vocabulary tokens get zipf 0 from wordfreq, which already reads as
    "maximally rare" on this scale, so no special handling is needed.
    """

    name = "freq"

    def __init__(self, lang: str = "ro"):
        from wordfreq import zipf_frequency

        self._zipf = zipf_frequency
        self.lang = lang

    def score(self, sents: list[str]) -> list[float]:
        out = []
        for s in sents:
            w = _words(s)
            if not w:
                out.append(0.0)
                continue
            out.append(-sum(self._zipf(x.lower(), self.lang) for x in w) / len(w))
        return out


class SurprisalSelector(SentenceSelector):
    """Mean GPT-2 token surprisal (nats/token).

    Uses the same GPT-2 backbone as the gaze models, so this arm isolates
    "what a plain LM finds unpredictable" from "what readers re-read".
    """

    name = "surprisal"

    def __init__(self, device: torch.device,
                 model_name: str = "readerbench/RoGPT2-base"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def score(self, sents: list[str]) -> list[float]:
        out = []
        for s in sents:
            ids = self.tok(
                re.sub(r"\s+", " ", s).strip(), return_tensors="pt", truncation=True
            )["input_ids"].to(self.device)
            if ids.size(1) < 2:
                out.append(0.0)
                continue
            logits = self.lm(ids).logits[:, :-1]
            targets = ids[:, 1:]
            nll = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="mean",
            )
            out.append(float(nll))
        return out


class GazeHeadSelector(SentenceSelector):
    """Mean-per-token predicted RR or FPRT from the trained gaze models.

    head='rr' reproduces SurgicalRewriter.score_sentences bit-for-bit
    (verified against stored mean_rr_per_iter on the released v3 runs).
    head='fprt' ranks by the *other* gaze signal, testing whether any gaze
    head localizes difficulty or specifically the regression head.
    """

    def __init__(self, scorer, head: str = "rr"):
        assert head in ("rr", "fprt")
        self.scorer = scorer
        self.head = head
        self.name = head
        self.uses_min_rr = head in _RR_SCALE

    @torch.no_grad()
    def score(self, sents: list[str]) -> list[float]:
        if not sents:
            return []
        fprt_sums, rr_sums = self.scorer.score(sents)
        sums = rr_sums if self.head == "rr" else fprt_sums
        enc = self.scorer.tokenizer(
            [re.sub(r"\s+", " ", s).strip() for s in sents],
            padding=True, truncation=True, return_tensors="pt",
        )
        lengths = enc["attention_mask"].sum(dim=1).clamp(min=1)
        return (sums.cpu() / lengths.cpu()).tolist()


def build_selector(name: str, *, scorer=None, device=None, seed: int = 0,
                   lang: str = "ro") -> SentenceSelector:
    if name == "rr":
        return GazeHeadSelector(scorer, head="rr")
    if name == "fprt":
        return GazeHeadSelector(scorer, head="fprt")
    if name == "random":
        return RandomSelector(seed=seed)
    if name == "length":
        return LengthSelector()
    if name == "fkgl":
        return FKGLSelector()
    if name == "freq":
        return FrequencySelector(lang=lang)
    if name == "surprisal":
        return SurprisalSelector(device)
    raise ValueError(f"Unknown selector: {name!r}")


SELECTOR_NAMES = ("rr", "fprt", "random", "length", "fkgl", "freq", "surprisal")


def pick_targets(scores: list[float], n_sents: int, *, top_frac: float,
                 floor_k: int, cap_k: int, min_score: float | None) -> list[int]:
    """Indices to rewrite, worst first. Mirrors SurgicalRewriter._pick_targets.

    `min_score` is applied only for selectors on the RR scale; for the others
    it is passed as None so the budget (and therefore the comparison) stays
    matched across arms.
    """
    if n_sents == 0:
        return []
    ranked = sorted(range(n_sents), key=lambda i: -scores[i])
    if min_score is not None:
        ranked = [i for i in ranked if scores[i] >= min_score]
    if not ranked:
        return []
    n_target = max(floor_k, min(cap_k, int(round(top_frac * n_sents))))
    return ranked[:n_target]
