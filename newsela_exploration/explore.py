# %% [markdown]
# # Newsela Corpus Exploration
#
# Notebook-style exploration of the Newsela article corpus.
# Run cells individually with `# %%` markers (VS Code / Jupyter / PyCharm).

# %% Imports & paths
from pathlib import Path
import pandas as pd

CORPUS_DIR = Path(__file__).parent.parent / "newsela_article_corpus_2016-01-29"
ARTICLES_DIR = CORPUS_DIR / "articles"
METADATA_CSV = CORPUS_DIR / "articles_metadata.csv"

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)


# %% Load metadata
meta = pd.read_csv(METADATA_CSV)
meta.shape


# %% Peek
meta.head()


# %% Helper to read an article body by filename
def load_article(filename: str) -> str:
    return (ARTICLES_DIR / filename).read_text(encoding="utf-8")


# %% Save a snapshot of the metadata for later reference
meta.to_parquet(OUT_DIR / "metadata.parquet", index=False)


# %% Articles per language
# Two views: total article files, and unique stories (slugs).
articles_per_lang = meta["language"].value_counts()
stories_per_lang = meta.groupby("language")["slug"].nunique()

print("Article files per language:")
print(articles_per_lang)
print("\nUnique stories (slugs) per language:")
print(stories_per_lang)


# %% Overlap between EN and ES slugs
# ES slugs follow the convention "<en-slug>-spanish", so strip the suffix to align.
en_slugs = set(meta.loc[meta["language"] == "en", "slug"])
es_slugs_raw = set(meta.loc[meta["language"] == "es", "slug"])
es_slugs = {s.removesuffix("-spanish") for s in es_slugs_raw}

shared = en_slugs & es_slugs
es_only = es_slugs - en_slugs
en_only = en_slugs - es_slugs

print(f"Slugs in EN:               {len(en_slugs)}")
print(f"Slugs in ES (suffix-stripped): {len(es_slugs)}")
print(f"ES translations of EN:     {len(shared)}")
print(f"ES without EN twin:        {len(es_only)} -> {sorted(es_only)}")
print(f"EN without ES translation: {len(en_only)}")
print(f"% of ES with EN twin:      {len(shared) / len(es_slugs):.1%}")
print(f"% of EN with ES translation: {len(shared) / len(en_slugs):.1%}")


# %% Keep only stories that have exactly 5 versions, per language
versions_per_story = meta.groupby(["language", "slug"]).size().rename("n_versions")
complete = versions_per_story[versions_per_story == 5].reset_index()

print("Stories with exactly 5 versions, by language:")
print(complete["language"].value_counts())

# Filter the metadata down to just those (language, slug) pairs.
meta5 = meta.merge(complete[["language", "slug"]], on=["language", "slug"], how="inner")
print(f"\nFiltered metadata rows: {len(meta5)}  (= {len(complete)} stories x 5 versions)")


# %% Split the 5-version articles into three folders: en_all, es_all, en_with_es
import shutil

SPLITS_DIR = Path(__file__).parent / "splits_with_5v"

# Find the set of base slugs that have a complete 5-version ladder in BOTH languages.
en_slugs_5 = set(meta5.loc[meta5["language"] == "en", "slug"])
es_slugs_5_stripped = {
    s.removesuffix("-spanish")
    for s in meta5.loc[meta5["language"] == "es", "slug"].unique()
}
shared_base_slugs = en_slugs_5 & es_slugs_5_stripped
shared_es_slugs = {s + "-spanish" for s in shared_base_slugs}

split_masks = {
    "en_all":      meta5["language"] == "en",
    "es_all":      meta5["language"] == "es",
    "en_with_es":  (meta5["language"] == "en") & meta5["slug"].isin(shared_base_slugs),
    "es_with_en":  (meta5["language"] == "es") & meta5["slug"].isin(shared_es_slugs),
}

for name, mask in split_masks.items():
    dest = SPLITS_DIR / name
    dest.mkdir(parents=True, exist_ok=True)
    filenames = meta5.loc[mask, "filename"]
    copied = skipped = 0
    for fname in filenames:
        target = dest / fname
        if target.exists():
            skipped += 1
            continue
        shutil.copy2(ARTICLES_DIR / fname, target)
        copied += 1
    print(f"{name:12s} -> {len(filenames)} files ({copied} new, {skipped} already present) at {dest}")

# Save the filtered metadata for downstream use.
meta5.to_parquet(OUT_DIR / "metadata_5versions.parquet", index=False)


# %% Sanity check: en_with_es and es_with_en are pair-for-pair aligned
def parse_filename(fname: str) -> tuple[str, int]:
    """'10dollarbill-woman.en.0.txt' -> ('10dollarbill-woman', 0)"""
    base_slug, _lang, version, _ext = fname.rsplit(".", 3)
    return base_slug.removesuffix("-spanish"), int(version)

en_keys = {parse_filename(p.name) for p in (SPLITS_DIR / "en_with_es").glob("*.txt")}
es_keys = {parse_filename(p.name) for p in (SPLITS_DIR / "es_with_en").glob("*.txt")}

en_only = en_keys - es_keys
es_only = es_keys - en_keys

assert len(en_keys) == len(es_keys), f"Size mismatch: en={len(en_keys)} es={len(es_keys)}"
assert not en_only, f"EN-only (base_slug, version) keys: {sorted(en_only)[:5]}"
assert not es_only, f"ES-only (base_slug, version) keys: {sorted(es_only)[:5]}"

n_stories = len({k[0] for k in en_keys})
print(f"OK — {len(en_keys)} (base_slug, version) pairs match on both sides.")
print(f"     {n_stories} stories x 5 versions = {n_stories * 5} expected, {len(en_keys)} found.")



# %% Compare EN vs ES grade levels for the same (slug, version)
# Build a normalized slug so EN and ES rows can be joined on it.
meta5 = meta5.assign(
    base_slug=meta5["slug"].str.removesuffix("-spanish")
)

en5 = meta5[meta5["language"] == "en"][["base_slug", "version", "grade_level"]]
es5 = meta5[meta5["language"] == "es"][["base_slug", "version", "grade_level"]]

paired = en5.merge(
    es5,
    on=["base_slug", "version"],
    suffixes=("_en", "_es"),
)
paired["grade_diff"] = paired["grade_level_en"] - paired["grade_level_es"]

print(f"Paired (base_slug, version) rows: {len(paired)}")
print(f"Unique stories paired:           {paired['base_slug'].nunique()}\n")

print("Grade level agreement per version:")
agreement = (
    paired.groupby("version")
    .agg(
        n=("grade_diff", "size"),
        identical=("grade_diff", lambda s: (s == 0).sum()),
        mean_diff=("grade_diff", "mean"),
        std_diff=("grade_diff", "std"),
    )
    .round(3)
)
agreement["pct_identical"] = (agreement["identical"] / agreement["n"]).round(3)
print(agreement)


# %% Variance between version and grade_level (en_all subset)
en_all = meta5[meta5["language"] == "en"]

print(f"en_all rows: {len(en_all)}  (= {en_all['slug'].nunique()} stories x 5 versions)\n")

per_version = (
    en_all.groupby("version")["grade_level"]
    .agg(["count", "mean", "std", "var", "min", "max",
          lambda s: s.quantile(0.25),
          "median",
          lambda s: s.quantile(0.75),
          "nunique"])
    .round(3)
)
per_version.columns = ["count", "mean", "std", "var", "min", "max", "q25", "median", "q75", "n_distinct_grades"]
# print("Grade-level stats per version:")
# print(per_version)

print("\nGrade-level value counts per version (how often each grade shows up):")
print(en_all.groupby("version")["grade_level"].value_counts().unstack(fill_value=0))

# Correlation between version index and grade_level (Spearman ranks, Pearson linear).
print("\nCorrelation (en_all):")
print(f"  Pearson  version vs grade_level: {en_all['version'].corr(en_all['grade_level']):.4f}")
print(f"  Spearman version vs grade_level: {en_all['version'].corr(en_all['grade_level'], method='spearman'):.4f}")


# %% Documents per grade_level, per split folder
# Use meta5 + split_masks (already defined above) as the source of truth.
rows = []
for name, mask in split_masks.items():
    counts = meta5.loc[mask, "grade_level"].value_counts().sort_index()
    rows.append(counts.rename(name))

grade_by_split = pd.concat(rows, axis=1).fillna(0).astype(int)
grade_by_split.index.name = "grade_level"
grade_by_split.loc["TOTAL"] = grade_by_split.sum()

print("Documents per grade_level, per split folder:")
print(grade_by_split)

# %%
