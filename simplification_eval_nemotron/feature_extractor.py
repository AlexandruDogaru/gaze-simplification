"""Extract ReaderBench + readability features for an arbitrary text string,
producing a row that matches the LightGBM training column order.

Designed to be run inside the ReaderBench venv:
  readerbench/.venv/bin/python

The 3 functions you actually call:
  - load_feature_spec(...)  -> dict (column order from booster training)
  - features_for_text(text) -> dict of 3732 floats
  - predict_grade(text)     -> float
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Vendored ReaderBench
RB_ROOT = (Path(__file__).resolve().parents[1] / "readerbench/ReaderBench")
if str(RB_ROOT) not in sys.path:
    sys.path.insert(0, str(RB_ROOT))

# Quiet ReaderBench's INFO logger
import logging
logging.getLogger("rb.utils.rblogger").setLevel(logging.WARNING)
logging.getLogger("rb").setLevel(logging.WARNING)

import textstat
from wordfreq import zipf_frequency

MODELS_DIR = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron/models")
FEAT_SPEC_PATH = MODELS_DIR / "lgbm_grade_level_en.features.json"
BOOSTER_PATH = MODELS_DIR / "lgbm_grade_level_en.txt"


WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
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


def readability_features(text: str) -> dict:
    """Eight features matching newsela_exploration/features_readability.py."""
    toks = word_tokens(text)
    n_words = len(toks)
    n_sents = sentence_count(text)

    avg_word_len = float(np.mean([len(t) for t in toks])) if toks else 0.0
    avg_sent_len = n_words / n_sents
    mean_zipf = float(np.mean([zipf_frequency(t, "en") for t in toks])) if toks else 0.0

    return {
        "gunning_fog":  float(textstat.gunning_fog(text)),
        "smog_index":   float(textstat.smog_index(text)),
        "fkgl":         float(textstat.flesch_kincaid_grade(text)),
        "fre":          float(textstat.flesch_reading_ease(text)),
        "avg_word_len": avg_word_len,
        "avg_sent_len": avg_sent_len,
        "mean_zipf":    mean_zipf,
        "mtld":         mtld(toks),
    }


@lru_cache(maxsize=1)
def _get_rb_model():
    """Load the EN word2vec coca model once. Heavy: ~5s on first call."""
    from rb.similarity.vector_model import VectorModelType
    from rb.similarity.vector_model_factory import create_vector_model
    from rb.core.lang import Lang
    return create_vector_model(Lang.EN, VectorModelType.from_str("word2vec"), "coca")


def readerbench_features(text: str) -> dict:
    """Compute the full ReaderBench EN index set for a single text."""
    from rb.core.lang import Lang
    from rb.core.document import Document
    from rb.complexity.complexity_index import compute_indices
    from rb.cna.cna_graph import CnaGraph

    en_w2v = _get_rb_model()
    doc = Document(lang=Lang.EN, text=text)
    cna = CnaGraph(docs=doc, models=[en_w2v])
    compute_indices(doc=doc, cna_graph=cna)
    return {str(k): float(v) for k, v in doc.indices.items()}


@lru_cache(maxsize=1)
def load_feature_spec() -> dict:
    return json.loads(FEAT_SPEC_PATH.read_text())


def features_for_text(text: str) -> dict[str, float]:
    """Produce a dict with every feature column the booster expects, in order."""
    spec = load_feature_spec()
    feature_cols: list[str] = spec["feature_cols"]

    rb_feats = readerbench_features(text)
    read_feats = readability_features(text)

    combined = {**rb_feats, **read_feats}

    missing = [c for c in feature_cols if c not in combined]
    if missing:
        # Don't silently fill with zeros — that biases the prediction. Warn loudly.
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
    # Smoke test: predict grade for v0 and v4 of one article and print.
    art_dir = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
    slug = "10dollarbill-woman"
    for v in (0, 4):
        text = (art_dir / f"{slug}.en.{v}.txt").read_text(encoding="utf-8").strip()
        print(f"Predicting grade for {slug} v{v} ... ", end="", flush=True)
        g = predict_grade(text)
        print(f"grade_pred = {g:.3f}")
