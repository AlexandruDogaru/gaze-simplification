# %% [markdown]
# # Grouped k-fold CV: Ridge on all ReaderBench features (English)
#
# Same setup as cv_readerbench.py, but Ridge with an alpha sweep. With 3700+
# heavily collinear features, regularization is doing real work here.
#
# Features are standardized before fitting so alpha penalizes each coefficient
# on a comparable scale. The scaler is refit per fold to avoid val-set leakage.

# %% Imports & paths
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).parent / "outputs"
SPLITS_CSV = OUT_DIR / "splits_en_80_20.csv"
FEATURES_CSV = REPO_ROOT / "readerbench" / "outputs" / "en_all_readerbench_clean.csv"
READABILITY_PARQUET = OUT_DIR / "features_en_readability.parquet"

N_SPLITS = 5
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0]
ID_COLS = ["filename", "slug", "version", "grade_level"]
READABILITY_COLS = [
    "gunning_fog", "smog_index", "fkgl", "fre",
    "avg_word_len", "avg_sent_len", "mean_zipf", "mtld",
]


# %% Load features + split, attach split, keep train pool only
features = pd.read_csv(FEATURES_CSV)
readability = pd.read_parquet(READABILITY_PARQUET)[["slug", "version", *READABILITY_COLS]]
splits = pd.read_csv(SPLITS_CSV)

features = features.merge(readability, on=["slug", "version"], how="inner")
assert features[READABILITY_COLS].notna().all().all(), "Missing readability values"

feature_cols = [c for c in features.columns if c not in ID_COLS]
print(f"ReaderBench + readability features: {len(feature_cols)} columns across {len(features)} docs")

en = features.merge(splits, on="slug", how="left")
assert en["split"].notna().all(), "Every English slug must be assigned to a split"

train_pool = en[en["split"] == "train"].reset_index(drop=True)
print(f"Train pool: {len(train_pool)} docs across {train_pool['slug'].nunique()} stories")


# %% Grouped k-fold CV across alphas
def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
        "within_1": float(np.mean(np.abs(y_pred - y_true) <= 1.0)),
    }


X = train_pool[feature_cols].to_numpy()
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
            **dict(zip(feature_cols, ridge_model.coef_)),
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

# Pick best alpha by mean MAE
mean_mae = per_fold.groupby("alpha")["mae"].mean()
best_alpha = mean_mae.idxmin()
print(f"\nBest alpha by mean MAE: {best_alpha}  (mean MAE = {mean_mae.loc[best_alpha]:.4f})")

best_summary = per_fold[per_fold["alpha"] == best_alpha][metric_cols].agg(["mean", "std"]).round(4)
print(f"\nBest-alpha CV summary:")
for col in metric_cols:
    m, s = best_summary.loc["mean", col], best_summary.loc["std", col]
    print(f"  {col:10s} = {m:.4f} ± {s:.4f}")

print(f"\nTop-10 |coef| at best alpha (averaged across folds):")
best_coefs = coefs[coefs["alpha"] == best_alpha][feature_cols].mean()
top = best_coefs.abs().sort_values(ascending=False).head(10)
print(best_coefs.loc[top.index].round(4))


# %% Persist
pd.concat(pred_rows, ignore_index=True).to_parquet(
    OUT_DIR / "cv_ridge_readerbench_predictions.parquet", index=False
)
per_fold.to_csv(OUT_DIR / "cv_ridge_readerbench_per_fold.csv", index=False)
coefs.to_csv(OUT_DIR / "cv_ridge_readerbench_coefs.csv", index=False)


# %% Held-out test-set evaluation: fit once at best alpha on full train pool, score once on test
test_pool = en[en["split"] == "test"].reset_index(drop=True)
assert set(train_pool["slug"]).isdisjoint(set(test_pool["slug"])), "Story leakage!"
print(f"\nTest pool: {len(test_pool)} docs across {test_pool['slug'].nunique()} stories")

X_tr = train_pool[feature_cols].to_numpy()
X_te = test_pool[feature_cols].to_numpy()
y_tr = train_pool["grade_level"].to_numpy()
y_te = test_pool["grade_level"].to_numpy()

final_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=best_alpha)),
]).fit(X_tr, y_tr)
y_pred_te = final_pipe.predict(X_te)

test_metrics = score(y_te, y_pred_te)
print(f"\nRidge (alpha={best_alpha}) — held-out test metrics:")
for k, v in test_metrics.items():
    print(f"  {k:10s} = {v:.4f}")

test_results = pd.DataFrame([{
    "model": "ridge_readerbench", "alpha": best_alpha, "n": len(y_te), **test_metrics,
}]).round(4)
test_results.to_csv(OUT_DIR / "test_eval_ridge_readerbench_results.csv", index=False)

test_pred = test_pool[["slug", "version", "grade_level"]].copy()
test_pred["model"] = "ridge_readerbench"
test_pred["alpha"] = best_alpha
test_pred["pred"] = y_pred_te
test_pred.to_parquet(OUT_DIR / "test_eval_ridge_readerbench_predictions.parquet", index=False)

# %%
