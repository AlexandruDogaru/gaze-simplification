"""Romanian counterpart of feature_extractor.py.

Extract ReaderBench (Lang.RO + word2vec readme) + readability + LEMI features
for an arbitrary Romanian text string, producing a row that matches the
RO LightGBM training column order.

Run inside the ReaderBench venv:
  readerbench/.venv/bin/python

Public API (mirrors feature_extractor.py):
  load_feature_spec()       -> dict (with feature_cols + lemi_norm)
  features_for_text(text)   -> dict[str, float] of ~671 values
  predict_grade(text)       -> float (predicted grade_level)
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

# Vendored ReaderBench
RB_ROOT = (Path(__file__).resolve().parents[1] / "readerbench/ReaderBench")
if str(RB_ROOT) not in sys.path:
    sys.path.insert(0, str(RB_ROOT))

import logging
logging.getLogger("rb.utils.rblogger").setLevel(logging.WARNING)
logging.getLogger("rb").setLevel(logging.WARNING)

import textstat
from wordfreq import zipf_frequency

MODELS_DIR = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron/models")
FEAT_SPEC_PATH = MODELS_DIR / "lgbm_grade_level_ro.features.json"
BOOSTER_PATH = MODELS_DIR / "lgbm_grade_level_ro.txt"

# textstat needs to be told to use Romanian syllable rules.
textstat.set_lang("ro")
# Silence the one-time "no easy_words for ro" warning (we don't use dale_chall).
warnings.filterwarnings("ignore", message=".*easy words vocabulary for ro.*")


# %% Tokenization (matches features_readability_ro.py exactly)
WORD_RE = re.compile(r"[A-Za-zĂÂÎȘȚăâîșțȘȚşţŞŢ]+(?:[-'][A-Za-zĂÂÎȘȚăâîșțȘȚşţŞŢ]+)?")
SENT_SPLIT_RE = re.compile(r"[.!?]+\s+")


def word_tokens(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def sentence_count(text: str) -> int:
    parts = [p for p in SENT_SPLIT_RE.split(text) if p.strip()]
    return max(len(parts), 1)


def _mtld_one_pass(tokens: list[str], threshold: float = 0.72) -> float:
    if not tokens:
        return 0.0
    types: set[str] = set()
    token_count = 0
    factors = 0.0
    for tok in tokens:
        types.add(tok)
        token_count += 1
        ttr = len(types) / token_count
        if ttr <= threshold:
            factors += 1
            types.clear()
            token_count = 0
    if token_count > 0:
        ttr = len(types) / token_count if token_count else 1.0
        partial = (1.0 - ttr) / (1.0 - threshold) if ttr < 1.0 else 0.0
        factors += partial
    return len(tokens) / factors if factors > 0 else float(len(tokens))


def mtld(tokens: list[str], threshold: float = 0.72) -> float:
    fwd = _mtld_one_pass(tokens, threshold)
    bwd = _mtld_one_pass(list(reversed(tokens)), threshold)
    return (fwd + bwd) / 2.0


def readability_features(text: str, lemi_norm: dict) -> dict:
    """Nine features: 8 base + LEMI (z-scored using training-corpus stats)."""
    toks = word_tokens(text)
    n_words = len(toks)
    n_sents = sentence_count(text)

    avg_word_len = float(np.mean([len(t) for t in toks])) if toks else 0.0
    avg_sent_len = n_words / n_sents
    mean_zipf = float(np.mean([zipf_frequency(t, "ro") for t in toks])) if toks else 0.0

    n_syll = textstat.syllable_count(text)
    avg_syll_per_word = n_syll / n_words if n_words else 0.0
    pct_long_words = (
        sum(1 for t in toks if textstat.syllable_count(t) >= 4) / n_words
        if n_words else 0.0
    )

    components = {
        "_avg_syll_per_word": avg_syll_per_word,
        "_avg_words_per_sentence": avg_sent_len,
        "_pct_long_words": pct_long_words,
    }
    means = lemi_norm["mean"]
    stds = lemi_norm["std"]
    z_vals = [(components[k] - means[k]) / stds[k] for k in lemi_norm["terms"]]
    lemi = float(np.mean(z_vals))

    return {
        "gunning_fog":  float(textstat.gunning_fog(text)),
        "smog_index":   float(textstat.smog_index(text)),
        "fkgl":         float(textstat.flesch_kincaid_grade(text)),
        "fre":          float(textstat.flesch_reading_ease(text)),
        "avg_word_len": avg_word_len,
        "avg_sent_len": avg_sent_len,
        "mean_zipf":    mean_zipf,
        "mtld":         mtld(toks),
        "lemi":         lemi,
    }


@lru_cache(maxsize=1)
def _get_rb_model():
    """Load the RO word2vec readme model once. Heavy: a few seconds on first call."""
    from rb.similarity.vector_model import VectorModelType
    from rb.similarity.vector_model_factory import create_vector_model
    from rb.core.lang import Lang
    return create_vector_model(Lang.RO, VectorModelType.from_str("word2vec"), "readme")


def readerbench_features(text: str) -> dict:
    """Compute the full ReaderBench RO index set for a single text."""
    from rb.core.lang import Lang
    from rb.core.document import Document
    from rb.complexity.complexity_index import compute_indices
    from rb.cna.cna_graph import CnaGraph

    ro_w2v = _get_rb_model()
    doc = Document(lang=Lang.RO, text=text)
    cna = CnaGraph(docs=doc, models=[ro_w2v])
    compute_indices(doc=doc, cna_graph=cna)
    return {str(k): float(v) for k, v in doc.indices.items()}


@lru_cache(maxsize=1)
def load_feature_spec() -> dict:
    return json.loads(FEAT_SPEC_PATH.read_text())


def features_for_text(text: str) -> dict[str, float]:
    """Produce a dict with every feature column the booster expects, in order."""
    spec = load_feature_spec()
    feature_cols: list[str] = spec["feature_cols"]
    lemi_norm = spec["lemi_norm"]

    rb_feats = readerbench_features(text)
    read_feats = readability_features(text, lemi_norm)

    combined = {**rb_feats, **read_feats}

    missing = [c for c in feature_cols if c not in combined]
    if missing:
        warnings.warn(
            f"{len(missing)} feature columns missing from extracted set "
            f"(filling with 0.0). First 5: {missing[:5]}"
        )
        for c in missing:
            combined[c] = 0.0

    return {c: float(combined[c]) for c in feature_cols}


@lru_cache(maxsize=1)
def _get_booster():
    import lightgbm as lgb
    return lgb.Booster(model_file=str(BOOSTER_PATH))


def predict_grade(text: str) -> float:
    spec = load_feature_spec()
    feature_cols = spec["feature_cols"]
    feats = features_for_text(text)
    X = np.array([[feats[c] for c in feature_cols]], dtype=np.float64)
    booster = _get_booster()
    return float(booster.predict(X)[0])


if __name__ == "__main__":
    art_dir = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/ro_all")
    slug = "10dollarbill-woman"
    for v in (0, 4):
        text = (art_dir / f"{slug}.ro.{v}.txt").read_text(encoding="utf-8").strip()
        print(f"Predicting grade for {slug} v{v} ... ", end="", flush=True)
        g = predict_grade(text)
        print(f"grade_pred = {g:.3f}")
