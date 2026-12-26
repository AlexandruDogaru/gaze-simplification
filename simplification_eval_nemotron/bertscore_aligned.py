"""Sentence-aligned BERTScore for length-asymmetric simplification pairs.

Pipeline:
  1. Split hyp and ref into sentences (nltk).
  2. Embed each sentence with a SentenceTransformer (default: all-mpnet-base-v2).
  3. Vecalign-style m-to-n alignment via dynamic programming, allowing
     hyp-to-ref window sizes in {1, 2, 3, 4} on each side (with a similarity
     floor so junk pairings are rejected and become "deletes").
  4. For each aligned span pair, concat the hyp sentences and the ref sentences
     into two strings, then compute BERTScore (roberta-large, layer 17).
  5. Macro-average per-pair F1 (and P, R), with diagnostics on alignment rate.

Public API:
  aligned_bertscore(hyp: str, ref: str, **kwargs) -> dict
    keys: F1, P, R, F1_raw, P_raw, R_raw,
          n_pairs_aligned, n_hyp_sents, n_ref_sents,
          pct_hyp_aligned, pct_ref_aligned
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import numpy as np


# --- NLTK sentence tokenizer (download punkt on first use) ----------------
import nltk
def _ensure_punkt():
    try:
        from nltk.tokenize import sent_tokenize
        sent_tokenize("hi.")
    except LookupError:
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)

_ensure_punkt()
from nltk.tokenize import sent_tokenize  # noqa: E402


# --- Sentence embedder (lazy) ---------------------------------------------
@lru_cache(maxsize=2)
def _get_embedder(name: str):
    from sentence_transformers import SentenceTransformer
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(name, device=device)


# Per-language defaults for the two models used in aligned scoring.
LANG_DEFAULTS = {
    "en": {
        "align_model": "all-mpnet-base-v2",
        "bertscore_model": "roberta-large",
        "bertscore_num_layers": 17,
        "bertscore_lang": "en",
    },
    "ro": {
        # Multilingual sentence embedder for RO sentence alignment.
        "align_model": "paraphrase-multilingual-mpnet-base-v2",
        # XLM-R large is the standard non-English BERTScore model.
        "bertscore_model": "xlm-roberta-large",
        # bert-score has a published default layer for xlm-roberta-large.
        "bertscore_num_layers": 17,
        # lang="other" disables the English baseline rescaling; bert-score
        # has baseline rescalers per language and "ro" isn't shipped, so we
        # keep raw values (and report them).
        "bertscore_lang": "ro",
    },
}


def _embed(sents: List[str], model_name: str) -> np.ndarray:
    model = _get_embedder(model_name)
    return np.asarray(model.encode(sents, convert_to_numpy=True, normalize_embeddings=True))


# --- BERTScore (lazy load) ------------------------------------------------
@lru_cache(maxsize=4)
def _get_bertscorer(rescale: bool, lang: str = "en"):
    from bert_score import BERTScorer
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = LANG_DEFAULTS[lang]
    # bert-score has baseline files only for some languages. Romanian isn't
    # one of them — if rescale=True for ro, the lib will fall back to raw
    # scores anyway. We still pass the flag through so EN keeps rescaling.
    kwargs = dict(
        model_type=cfg["bertscore_model"],
        num_layers=cfg["bertscore_num_layers"],
        lang=cfg["bertscore_lang"],
        device=device,
    )
    if lang == "en":
        kwargs["rescale_with_baseline"] = rescale
    else:
        # For ro we don't pass rescale_with_baseline so bert-score doesn't
        # error out looking for a missing baseline TSV; both scorers are
        # effectively "raw" for ro.
        kwargs["rescale_with_baseline"] = False
    return BERTScorer(**kwargs)


def _bertscore_pairs(cands: List[str], refs: List[str], lang: str = "en") -> dict:
    """Returns rescaled + raw P/R/F1 (lists). For non-EN, rescaled == raw."""
    rescaled = _get_bertscorer(True, lang)
    raw = _get_bertscorer(False, lang) if lang == "en" else rescaled
    P, R, F1 = rescaled.score(cands, refs, batch_size=32)
    if lang == "en":
        P_raw, R_raw, F1_raw = raw.score(cands, refs, batch_size=32)
    else:
        P_raw, R_raw, F1_raw = P, R, F1
    return {
        "P": P.tolist(), "R": R.tolist(), "F1": F1.tolist(),
        "P_raw": P_raw.tolist(), "R_raw": R_raw.tolist(), "F1_raw": F1_raw.tolist(),
    }


# --- Vecalign-style m-to-n alignment --------------------------------------
# Search space: at each step we can pair (a hyp sentences) to (b ref sentences),
# with (a, b) in ALLOWED_SHAPES (a==0 means "ref-only span = deletion in hyp"
# and b==0 means "hyp-only span = inserted by hyp"). Quality of a paired span
# = mean cosine sim of the implied sentence-to-sentence matches (we take it as
# cos(mean_pool_hyp, mean_pool_ref) which is consistent because embeddings are
# normalized).
# Cost of a deletion/insertion is a fixed penalty.
ALLOWED_PAIRS = [(1,1),(1,2),(2,1),(1,3),(3,1),(2,2),(1,4),(4,1),(2,3),(3,2)]
# Penalty for skipping a sentence (insertion or deletion). Negative-of-similarity scale.
SKIP_COST = 0.4   # any pair below this cosine is also treated as a skip.

def _span_sim(hyp_emb: np.ndarray, ref_emb: np.ndarray,
              i: int, a: int, j: int, b: int) -> float:
    """Mean-pooled cosine between hyp[i:i+a] and ref[j:j+b]."""
    h = hyp_emb[i:i+a].mean(axis=0)
    r = ref_emb[j:j+b].mean(axis=0)
    # embeddings are already L2-normalized; mean is not, so renormalize.
    h /= max(np.linalg.norm(h), 1e-8)
    r /= max(np.linalg.norm(r), 1e-8)
    return float(np.dot(h, r))


def _align(hyp_sents: List[str], ref_sents: List[str],
           model_name: str) -> List[Tuple[Tuple[int,int], Tuple[int,int], float]]:
    """Return list of (hyp_span, ref_span, sim) where each span is (start, length).
    Skipped sentences are NOT returned — only positive alignments above SKIP_COST.
    """
    n = len(hyp_sents)
    m = len(ref_sents)
    if n == 0 or m == 0:
        return []

    hyp_emb = _embed(hyp_sents, model_name)
    ref_emb = _embed(ref_sents, model_name)

    # DP table: dp[i][j] = best score covering hyp[:i], ref[:j]; bt = backpointer.
    NEG_INF = -1e18
    dp = [[NEG_INF] * (m + 1) for _ in range(n + 1)]
    bt = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(n + 1):
        for j in range(m + 1):
            if dp[i][j] == NEG_INF:
                continue
            # Option: skip a hyp sentence (insertion)
            if i < n:
                cand = dp[i][j] - SKIP_COST
                if cand > dp[i+1][j]:
                    dp[i+1][j] = cand
                    bt[i+1][j] = (i, j, 1, 0, None)  # skip-hyp, no sim
            # Option: skip a ref sentence (deletion)
            if j < m:
                cand = dp[i][j] - SKIP_COST
                if cand > dp[i][j+1]:
                    dp[i][j+1] = cand
                    bt[i][j+1] = (i, j, 0, 1, None)
            # Option: align (a, b)
            for (a, b) in ALLOWED_PAIRS:
                if i + a > n or j + b > m:
                    continue
                sim = _span_sim(hyp_emb, ref_emb, i, a, j, b)
                # If similarity is below SKIP_COST, the move is dominated by skip+skip.
                # Still allow it (DP will pick the better path).
                cand = dp[i][j] + sim
                if cand > dp[i+a][j+b]:
                    dp[i+a][j+b] = cand
                    bt[i+a][j+b] = (i, j, a, b, sim)

    # Backtrace from (n, m)
    pairs = []
    i, j = n, m
    while (i, j) != (0, 0):
        step = bt[i][j]
        if step is None:
            break
        pi, pj, a, b, sim = step
        if a > 0 and b > 0 and sim is not None and sim >= SKIP_COST:
            pairs.append(((pi, a), (pj, b), sim))
        i, j = pi, pj
    pairs.reverse()
    return pairs


def aligned_bertscore(hyp: str, ref: str,
                      lang: str = "en",
                      align_model: str | None = None) -> dict:
    cfg = LANG_DEFAULTS[lang]
    if align_model is None:
        align_model = cfg["align_model"]
    hyp_sents = [s.strip() for s in sent_tokenize(hyp) if s.strip()]
    ref_sents = [s.strip() for s in sent_tokenize(ref) if s.strip()]
    if not hyp_sents or not ref_sents:
        return {
            "F1": 0.0, "P": 0.0, "R": 0.0,
            "F1_raw": 0.0, "P_raw": 0.0, "R_raw": 0.0,
            "n_pairs_aligned": 0,
            "n_hyp_sents": len(hyp_sents), "n_ref_sents": len(ref_sents),
            "pct_hyp_aligned": 0.0, "pct_ref_aligned": 0.0,
        }

    pairs = _align(hyp_sents, ref_sents, align_model)
    if not pairs:
        return {
            "F1": 0.0, "P": 0.0, "R": 0.0,
            "F1_raw": 0.0, "P_raw": 0.0, "R_raw": 0.0,
            "n_pairs_aligned": 0,
            "n_hyp_sents": len(hyp_sents), "n_ref_sents": len(ref_sents),
            "pct_hyp_aligned": 0.0, "pct_ref_aligned": 0.0,
        }

    # Build hyp_text and ref_text per aligned span.
    cand_strs, ref_strs = [], []
    n_hyp_aligned = 0
    n_ref_aligned = 0
    for (hi, ha), (rj, rb), _sim in pairs:
        cand_strs.append(" ".join(hyp_sents[hi:hi+ha]))
        ref_strs.append(" ".join(ref_sents[rj:rj+rb]))
        n_hyp_aligned += ha
        n_ref_aligned += rb

    res = _bertscore_pairs(cand_strs, ref_strs, lang=lang)
    F1 = float(np.mean(res["F1"]))
    P = float(np.mean(res["P"]))
    R = float(np.mean(res["R"]))
    F1_raw = float(np.mean(res["F1_raw"]))
    P_raw = float(np.mean(res["P_raw"]))
    R_raw = float(np.mean(res["R_raw"]))

    return {
        "F1": F1, "P": P, "R": R,
        "F1_raw": F1_raw, "P_raw": P_raw, "R_raw": R_raw,
        "n_pairs_aligned": len(pairs),
        "n_hyp_sents": len(hyp_sents), "n_ref_sents": len(ref_sents),
        "pct_hyp_aligned": n_hyp_aligned / len(hyp_sents),
        "pct_ref_aligned": n_ref_aligned / len(ref_sents),
    }


def doc_bertscore(hyp: str, ref: str, lang: str = "en") -> dict:
    """Whole-doc BERTScore (no alignment). Length-sensitive, diagnostic only."""
    res = _bertscore_pairs([hyp], [ref], lang=lang)
    return {
        "F1": float(res["F1"][0]), "P": float(res["P"][0]), "R": float(res["R"][0]),
        "F1_raw": float(res["F1_raw"][0]),
    }


if __name__ == "__main__":
    # Smoke: score one Nemotron output against v0 and against v4.
    from pathlib import Path
    OUT = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron/outputs/generated")
    ART = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
    slug = "10dollarbill-woman"
    gen = (OUT / f"{slug}.en.nemotron.txt").read_text(encoding="utf-8").strip()
    v0 = (ART / f"{slug}.en.0.txt").read_text(encoding="utf-8").strip()
    v4 = (ART / f"{slug}.en.4.txt").read_text(encoding="utf-8").strip()

    print(f"gen sentences: {len(sent_tokenize(gen))}, v0 sentences: {len(sent_tokenize(v0))}, v4 sentences: {len(sent_tokenize(v4))}")

    print("\nGen vs v4 (a reference):")
    r = aligned_bertscore(gen, v4)
    print(f"  aligned F1={r['F1']:.4f}  P={r['P']:.4f}  R={r['R']:.4f}  raw_F1={r['F1_raw']:.4f}")
    print(f"  n_pairs={r['n_pairs_aligned']}  hyp_aligned={r['pct_hyp_aligned']:.0%}  ref_aligned={r['pct_ref_aligned']:.0%}")

    print("\nGen vs v0 (source):")
    r = aligned_bertscore(gen, v0)
    print(f"  aligned F1={r['F1']:.4f}  P={r['P']:.4f}  R={r['R']:.4f}  raw_F1={r['F1_raw']:.4f}")
    print(f"  n_pairs={r['n_pairs_aligned']}  hyp_aligned={r['pct_hyp_aligned']:.0%}  ref_aligned={r['pct_ref_aligned']:.0%}")

    print("\nDoc-level Gen vs v0 (length-sensitive diagnostic):")
    d = doc_bertscore(gen, v0)
    print(f"  F1={d['F1']:.4f}  raw_F1={d['F1_raw']:.4f}")
