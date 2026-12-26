# %% [markdown]
# # Readability features for English Newsela
#
# Computes 8 readability/lexical features per article and writes them to
# outputs/features_en_readability.parquet so downstream notebooks (CV with
# linear regression, ridge, etc.) read features once instead of recomputing
# them every time.
#
# Features:
#   gunning_fog    — textstat.gunning_fog
#   smog_index     — textstat.smog_index
#   fkgl           — textstat.flesch_kincaid_grade
#   fre            — textstat.flesch_reading_ease   (higher = easier; sign-flipped wrt others)
#   avg_word_len   — mean characters per word token
#   avg_sent_len   — mean tokens per sentence
#   mean_zipf      — mean wordfreq.zipf_frequency across word tokens
#                    (higher = more common words = easier text)
#   mtld           — Measure of Textual Lexical Diversity (hand-rolled, threshold=0.72)

# %% Imports & paths
import re
from pathlib import Path

import numpy as np
import pandas as pd
import textstat
from wordfreq import zipf_frequency

CORPUS_DIR = Path(__file__).parent.parent / "newsela_article_corpus_2016-01-29"
ARTICLES_DIR = CORPUS_DIR / "articles"

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

META5_PARQUET = OUT_DIR / "metadata_5versions.parquet"
FEATURES_PARQUET = OUT_DIR / "features_en_readability.parquet"


# %% Tokenization helpers
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENT_SPLIT_RE = re.compile(r"[.!?]+\s+")


def word_tokens(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def sentence_count(text: str) -> int:
    # Mirror textstat's behavior loosely: any non-empty stretch ending in .!? is a sentence.
    parts = [p for p in SENT_SPLIT_RE.split(text) if p.strip()]
    return max(len(parts), 1)


# %% MTLD (Measure of Textual Lexical Diversity)
# McCarthy & Jarvis (2010). Walk the token stream and count "factors" — runs in
# which the type-token ratio falls from 1.0 down to `threshold` (0.72 is canonical).
# Average factor length is the MTLD. Compute forward + backward and average.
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
    # Partial factor at the end: interpolate by how far TTR fell toward threshold.
    if token_count > 0:
        ttr = len(types) / token_count if token_count else 1.0
        partial = (1.0 - ttr) / (1.0 - threshold) if ttr < 1.0 else 0.0
        factors += partial
    return len(tokens) / factors if factors > 0 else float(len(tokens))


def mtld(tokens: list[str], threshold: float = 0.72) -> float:
    fwd = _mtld_one_pass(tokens, threshold)
    bwd = _mtld_one_pass(list(reversed(tokens)), threshold)
    return (fwd + bwd) / 2.0


# %% Per-article feature extraction
def load_article(filename: str) -> str:
    return (ARTICLES_DIR / filename).read_text(encoding="utf-8")


def features_for_text(text: str) -> dict:
    toks = word_tokens(text)
    n_words = len(toks)
    n_sents = sentence_count(text)

    avg_word_len = float(np.mean([len(t) for t in toks])) if toks else 0.0
    avg_sent_len = n_words / n_sents

    # Zipf frequency: log10(occurrences per billion words). 7 = "the", 3 = rare.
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


# %% Load metadata, restrict to English, compute features for every article
meta5 = pd.read_parquet(META5_PARQUET)
en = meta5[meta5["language"] == "en"].reset_index(drop=True)
print(f"Computing features for {len(en)} English articles…")

FEATURE_COLS = [
    "gunning_fog", "smog_index", "fkgl", "fre",
    "avg_word_len", "avg_sent_len", "mean_zipf", "mtld",
]

records = []
for i, row in enumerate(en.itertuples(index=False), start=1):
    text = load_article(row.filename)
    feats = features_for_text(text)
    feats["filename"] = row.filename
    feats["slug"] = row.slug
    feats["version"] = row.version
    feats["grade_level"] = row.grade_level
    records.append(feats)
    if i % 1000 == 0:
        print(f"  {i}/{len(en)} done")

features = pd.DataFrame.from_records(records)
features = features[["slug", "version", "filename", "grade_level"] + FEATURE_COLS]
print(features.head())


# %% Sanity: no NaNs, reasonable ranges
nan_counts = features[FEATURE_COLS].isna().sum()
print("\nNaNs per feature column:")
print(nan_counts)
assert nan_counts.sum() == 0, "Unexpected NaNs in features"

print("\nFeature describe():")
print(features[FEATURE_COLS].describe().round(3))


# %% Correlation among features and with grade_level
corr = features[FEATURE_COLS + ["grade_level"]].corr().round(3)
print("\nFeature correlation matrix (Pearson):")
print(corr)


# %% Persist
features.to_parquet(FEATURES_PARQUET, index=False)
print(f"\nWrote {FEATURES_PARQUET}")

# %%
