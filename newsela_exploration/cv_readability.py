# %% [markdown]
# # Grouped k-fold CV: linear regression on readability features
#
# 5-fold GroupKFold (group = slug) on the train pool; test set sealed. Reads
# pre-computed readability features written by features_readability.py (EN) or
# features_readability_ro.py (RO).
#
# Select language with --lang en|ro. EN has 8 features, RO has 9 (adds `lemi`).

# %% Imports & paths
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

parser = argparse.ArgumentParser()
parser.add_argument("--lang", choices=["en", "ro"], default="en")
args, _ = parser.parse_known_args()
LANG = args.lang

OUT_DIR = Path(__file__).parent / "outputs"
SPLITS_CSV = OUT_DIR / "splits_en_80_20.csv"  # slug-keyed; shared across langs
FEATURES_PARQUET = OUT_DIR / f"features_{LANG}_readability.parquet"

N_SPLITS = 5
EN_FEATURE_COLS = [
    "gunning_fog", "smog_index", "fkgl", "fre",
    "avg_word_len", "avg_sent_len", "mean_zipf", "mtld",
]
RO_FEATURE_COLS = EN_FEATURE_COLS  # lemi DROPPED (mislabelled z-proxy; keep FKGL-RO/Fog/SMOG)
FEATURE_COLS = RO_FEATURE_COLS if LANG == "ro" else EN_FEATURE_COLS


# %% Load features + split, attach split, keep train pool only
features = pd.read_parquet(FEATURES_PARQUET)
splits = pd.read_csv(SPLITS_CSV)

lang_df = features.merge(splits, on="slug", how="left")
assert lang_df["split"].notna().all(), \
    f"Every {LANG} slug must be assigned to a split (via splits_en_80_20.csv)"

train_pool = lang_df[lang_df["split"] == "train"].reset_index(drop=True)
print(f"[{LANG}] Train pool: {len(train_pool)} docs across "
      f"{train_pool['slug'].nunique()} stories")


# %% Grouped k-fold CV
def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
        "within_1": float(np.mean(np.abs(y_pred - y_true) <= 1.0)),
    }


X = train_pool[FEATURE_COLS].to_numpy()
y = train_pool["grade_level"].to_numpy()
groups = train_pool["slug"].to_numpy()

gkf = GroupKFold(n_splits=N_SPLITS)

fold_rows = []
coef_rows = []
pred_rows = []
for fold, (tr, va) in enumerate(gkf.split(X, y, groups=groups)):
    model = LinearRegression().fit(X[tr], y[tr])
    y_pred = model.predict(X[va])

    metrics = score(y[va], y_pred)
    fold_rows.append({
        "fold": fold,
        "n_train": len(tr),
        "n_val": len(va),
        "intercept": float(model.intercept_),
        **metrics,
    })

    coef_rows.append({"fold": fold, **dict(zip(FEATURE_COLS, model.coef_))})

    val_chunk = train_pool.iloc[va][["slug", "version", "grade_level"]].copy()
    val_chunk["fold"] = fold
    val_chunk["pred"] = y_pred
    pred_rows.append(val_chunk)

per_fold = pd.DataFrame(fold_rows).round(4)
coefs = pd.DataFrame(coef_rows).round(4)
print("Per-fold results:")
print(per_fold)


# %% Aggregate metrics and coefficients
metric_cols = ["mae", "rmse", "r2", "within_1"]
summary = per_fold[metric_cols].agg(["mean", "std"]).round(4)
print("\nCV summary (mean ± std across folds):")
for col in metric_cols:
    m, s = summary.loc["mean", col], summary.loc["std", col]
    print(f"  {col:10s} = {m:.4f} ± {s:.4f}")

print("\nLearned coefficients per fold:")
print(coefs)
print("\nCoefficient mean ± std across folds:")
print(coefs[FEATURE_COLS].agg(["mean", "std"]).round(4))


# %% Persist
suffix = "" if LANG == "en" else f"_{LANG}"
pd.concat(pred_rows, ignore_index=True).to_parquet(
    OUT_DIR / f"cv_readability{suffix}_predictions.parquet", index=False
)
per_fold.to_csv(OUT_DIR / f"cv_readability{suffix}_per_fold.csv", index=False)
coefs.to_csv(OUT_DIR / f"cv_readability{suffix}_coefs.csv", index=False)
