# %% [markdown]
# # Readability features for Romanian Newsela
#
# Mirror of features_readability.py for English, adapted for RO. Reads articles
# directly from ../newsela_exploration/splits_with_5v/ro_all (filenames already
# follow slug.ro.version.txt). Grade-level is looked up by (slug, version) from
# articles_metadata.csv — same lookup the RB extractor uses, since Newsela's
# grade_level is a per-version property and language-agnostic.
#
# Features kept from the EN set (all syllable-based formulas use textstat's
# Romanian syllabifier via set_lang('ro')):
#   gunning_fog    — textstat.gunning_fog
#   smog_index     — textstat.smog_index
#   fkgl           — textstat.flesch_kincaid_grade
#   fre            — textstat.flesch_reading_ease
#   avg_word_len   — mean characters per word token
#   avg_sent_len   — mean tokens per sentence
#   mean_zipf      — mean wordfreq.zipf_frequency(lang='ro')
#   mtld           — hand-rolled, threshold 0.72
#
# Features dropped vs EN:
#   dale_chall — textstat has no RO easy-words list (warns and falls back to EN).
#
# Features added for RO:
#   lemi          — unweighted "LEMI-style" surface complexity (see below).
#
# LEMI definition used here (unweighted):
#   z(avg_syllables_per_word) + z(avg_words_per_sentence) + z(pct_long_words),
#   averaged. "Long words" are tokens with >= 4 syllables (the long-word
#   threshold used by Gunning fog & similar). z-scores are computed over the
#   full Romanian corpus so the metric is a per-document standardized score
#   centered at 0 with no a-priori weighting on any of the three terms.
#
# Output: outputs/features_ro_readability.parquet

# %% Imports & paths
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import textstat
from wordfreq import zipf_frequency

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTICLES_DIR = REPO_ROOT / "newsela_exploration" / "splits_with_5v" / "ro_all"
METADATA_CSV = REPO_ROOT / "newsela_article_corpus_2016-01-29" / "articles_metadata.csv"

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)
FEATURES_PARQUET = OUT_DIR / "features_ro_readability.parquet"

FNAME_RE = re.compile(r"^(?P<slug>.+)\.(?P<lang>[a-z]{2})\.(?P<version>\d+)\.txt$")

# Tell textstat to use Romanian syllable rules / norms for every formula call.
textstat.set_lang("ro")

# Silence the one-time "no easy_words for ro" warning since we don't use dale_chall.
warnings.filterwarnings("ignore", message=".*easy words vocabulary for ro.*")


# %% Tokenization
WORD_RE = re.compile(r"[A-Za-zĂÂÎȘȚăâîșțȘȚşţŞŢ]+(?:[-'][A-Za-zĂÂÎȘȚăâîșțȘȚşţŞŢ]+)?")
SENT_SPLIT_RE = re.compile(r"[.!?]+\s+")


def word_tokens(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def sentence_count(text: str) -> int:
    parts = [p for p in SENT_SPLIT_RE.split(text) if p.strip()]
    return max(len(parts), 1)


# %% MTLD (Measure of Textual Lexical Diversity)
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


# %% Per-article extraction
def features_for_text(text: str) -> dict:
    toks = word_tokens(text)
    n_words = len(toks)
    n_sents = sentence_count(text)

    avg_word_len = float(np.mean([len(t) for t in toks])) if toks else 0.0
    avg_sent_len = n_words / n_sents

    mean_zipf = float(np.mean([zipf_frequency(t, "ro") for t in toks])) if toks else 0.0

    # Terms for LEMI — note these are the raw values; standardisation happens
    # after we've seen the full corpus (see below).
    n_syll = textstat.syllable_count(text)
    avg_syll_per_word = n_syll / n_words if n_words else 0.0
    pct_long_words = (
        sum(1 for t in toks if textstat.syllable_count(t) >= 4) / n_words
        if n_words else 0.0
    )

    return {
        "gunning_fog":  float(textstat.gunning_fog(text)),
        "smog_index":   float(textstat.smog_index(text)),
        "fkgl":         float(textstat.flesch_kincaid_grade(text)),
        "fre":          float(textstat.flesch_reading_ease(text)),
        "avg_word_len": avg_word_len,
        "avg_sent_len": avg_sent_len,
        "mean_zipf":    mean_zipf,
        "mtld":         mtld(toks),
        # LEMI components — raw; LEMI itself is computed post-hoc.
        "_avg_syll_per_word": avg_syll_per_word,
        "_avg_words_per_sentence": avg_sent_len,
        "_pct_long_words": pct_long_words,
    }


def load_grade_lookup() -> dict:
    meta = pd.read_csv(METADATA_CSV)
    return {(r.slug, int(r.version)): float(r.grade_level) for r in meta.itertuples(index=False)}


# %% Walk ro_all, compute features per file
grade_lookup = load_grade_lookup()
files = sorted(f for f in ARTICLES_DIR.glob("*.txt") if f.is_file())
print(f"Computing features for {len(files)} Romanian articles…", flush=True)

records = []
for i, f in enumerate(files, start=1):
    m = FNAME_RE.match(f.name)
    if not m:
        print(f"  SKIP bad name: {f.name}")
        continue
    slug, _, version = m.group("slug"), m.group("lang"), int(m.group("version"))
    try:
        text = f.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = f.read_text(encoding="utf-8", errors="replace")
    feats = features_for_text(text)
    feats["filename"] = f.name
    feats["slug"] = slug
    feats["version"] = version
    feats["grade_level"] = grade_lookup.get((slug, version), float("nan"))
    records.append(feats)
    if i % 1000 == 0:
        print(f"  {i}/{len(files)} done", flush=True)

features = pd.DataFrame.from_records(records)


# %% Compute LEMI (unweighted z-score average of three surface terms)
# Also persist the per-component (mean, std) so inference on a single new text
# can apply the same standardization without seeing the corpus.
LEMI_TERMS = ["_avg_syll_per_word", "_avg_words_per_sentence", "_pct_long_words"]
lemi_mean = features[LEMI_TERMS].mean()
lemi_std = features[LEMI_TERMS].std(ddof=0)
z = (features[LEMI_TERMS] - lemi_mean) / lemi_std
features["lemi"] = z.mean(axis=1)

import json
LEMI_NORM_PATH = OUT_DIR / "lemi_norm_ro.json"
LEMI_NORM_PATH.write_text(json.dumps({
    "terms": LEMI_TERMS,
    "mean": {k: float(lemi_mean[k]) for k in LEMI_TERMS},
    "std":  {k: float(lemi_std[k])  for k in LEMI_TERMS},
    "n_docs": int(len(features)),
}, indent=2))
print(f"Wrote LEMI normalization stats -> {LEMI_NORM_PATH}")


# %% Tidy column order and sanity checks
FEATURE_COLS = [
    "gunning_fog", "smog_index", "fkgl", "fre",
    "avg_word_len", "avg_sent_len", "mean_zipf", "mtld",
    "lemi",
]
features = features[
    ["slug", "version", "filename", "grade_level"] + FEATURE_COLS
].sort_values(["slug", "version"]).reset_index(drop=True)

print(features.head())

nan_counts = features[FEATURE_COLS].isna().sum()
print("\nNaNs per feature column:")
print(nan_counts)
if features["grade_level"].isna().any():
    n_missing = int(features["grade_level"].isna().sum())
    print(f"\nNOTE: {n_missing} rows have no grade_level lookup (unexpected; check metadata)")

print("\nFeature describe():")
print(features[FEATURE_COLS].describe().round(3))

corr = features[FEATURE_COLS + ["grade_level"]].corr().round(3)
print("\nFeature correlation matrix (Pearson):")
print(corr)


# %% Persist
features.to_parquet(FEATURES_PARQUET, index=False)
print(f"\nWrote {FEATURES_PARQUET}")
