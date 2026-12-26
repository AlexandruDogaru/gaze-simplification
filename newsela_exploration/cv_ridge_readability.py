# %% [markdown]
# # Grouped k-fold CV: Ridge on readability features
#
# Same setup as cv_readability.py, with Ridge + alpha sweep. Features are
# standardized per fold (refit on train indices to avoid val leakage).
#
# Select language with --lang en|ro. EN: 8 features. RO: 9 features (adds `lemi`).

# %% Imports & paths
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

parser = argparse.ArgumentParser()
parser.add_argument("--lang", choices=["en", "ro"], default="en")
args, _ = parser.parse_known_args()
LANG = args.lang

OUT_DIR = Path(__file__).parent / "outputs"
SPLITS_CSV = OUT_DIR / "splits_en_80_20.csv"
FEATURES_PARQUET = OUT_DIR / f"features_{LANG}_readability.parquet"

N_SPLITS = 5
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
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
    f"Every {LANG} slug must be assigned to a split"

train_pool = lang_df[lang_df["split"] == "train"].reset_index(drop=True)
print(f"[{LANG}] Train pool: {len(train_pool)} docs across "
      f"{train_pool['slug'].nunique()} stories")


# %% Grouped k-fold CV across alphas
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
folds = list(gkf.split(X, y, groups=groups))

fold_rows = []
coef_rows = []
pred_rows = []
for alpha in ALPHAS:
    for fold, (tr, va) in enumerate(folds):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ])
        pipe.fit(X[tr], y[tr])
        y_pred = pipe.predict(X[va])

        ridge_model = pipe.named_steps["ridge"]
        metrics = score(y[va], y_pred)
        fold_rows.append({
            "alpha": alpha,
            "fold": fold,
            "intercept": float(ridge_model.intercept_),
            **metrics,
        })
        coef_rows.append({
            "alpha": alpha,
            "fold": fold,
            **dict(zip(FEATURE_COLS, ridge_model.coef_)),
        })

        val_chunk = train_pool.iloc[va][["slug", "version", "grade_level"]].copy()
        val_chunk["alpha"] = alpha
        val_chunk["fold"] = fold
        val_chunk["pred"] = y_pred
        pred_rows.append(val_chunk)

per_fold = pd.DataFrame(fold_rows).round(4)
coefs = pd.DataFrame(coef_rows).round(4)


# %% Aggregate per alpha
metric_cols = ["mae", "rmse", "r2", "within_1"]
summary = (
    per_fold.groupby("alpha")[metric_cols]
    .agg(["mean", "std"])
    .round(4)
)
print("CV summary per alpha (mean ± std across folds):")
print(summary)

mean_mae = per_fold.groupby("alpha")["mae"].mean()
best_alpha = mean_mae.idxmin()
print(f"\nBest alpha by mean MAE: {best_alpha}  (mean MAE = {mean_mae.loc[best_alpha]:.4f})")

best_summary = per_fold[per_fold["alpha"] == best_alpha][metric_cols].agg(["mean", "std"]).round(4)
print(f"\nBest-alpha CV summary:")
for col in metric_cols:
    m, s = best_summary.loc["mean", col], best_summary.loc["std", col]
    print(f"  {col:10s} = {m:.4f} ± {s:.4f}")

print(f"\nMean standardized coefficients at best alpha:")
print(coefs[coefs["alpha"] == best_alpha][FEATURE_COLS].mean().round(4).sort_values(ascending=False))


# %% Persist
suffix = "" if LANG == "en" else f"_{LANG}"
pd.concat(pred_rows, ignore_index=True).to_parquet(
    OUT_DIR / f"cv_ridge_readability{suffix}_predictions.parquet", index=False
)
per_fold.to_csv(OUT_DIR / f"cv_ridge_readability{suffix}_per_fold.csv", index=False)
coefs.to_csv(OUT_DIR / f"cv_ridge_readability{suffix}_coefs.csv", index=False)
