# %% [markdown]
# # Grouped k-fold CV: LightGBM on all ReaderBench + readability features (English)
#
# Same data, splits, and metrics as cv_ridge_readerbench.py, swapping the
# linear model for LightGBM. Sweeps a small grid (num_leaves x learning_rate x
# min_data_in_leaf), uses a per-fold validation set for early stopping, then
# refits the best config on the full train pool for held-out test eval.
#
# Note: LightGBM has no Apple MPS/Metal backend (its GPU build only targets
# CUDA/OpenCL on discrete GPUs). On this Mac, the right knob is CPU threads,
# so we set n_jobs=-1.

# %% Imports & paths
import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold


def log(msg: str) -> None:
    print(msg, flush=True)


# CLI: --smoke runs a tiny config to verify the pipeline end-to-end in seconds.
#      --lang en|ro selects the feature CSVs.
parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true",
                    help="Run a minimal CV (1 config, 2 folds, 100 trees) and skip test eval.")
parser.add_argument("--lang", choices=["en", "ro"], default="en",
                    help="Language; selects readerbench/readability feature files.")
args, _ = parser.parse_known_args()
SMOKE = args.smoke
LANG = args.lang

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).parent / "outputs"
SPLITS_CSV = OUT_DIR / "splits_en_80_20.csv"  # slug-keyed; shared across langs
FEATURES_CSV = REPO_ROOT / "readerbench" / "outputs" / f"{LANG}_all_readerbench_clean.csv"
READABILITY_PARQUET = OUT_DIR / f"features_{LANG}_readability.parquet"

N_SPLITS = 2 if SMOKE else 5
ID_COLS = ["filename", "slug", "version", "grade_level"]
EN_READABILITY_COLS = [
    "gunning_fog", "smog_index", "fkgl", "fre",
    "avg_word_len", "avg_sent_len", "mean_zipf", "mtld",
]
READABILITY_COLS = EN_READABILITY_COLS  # lemi DROPPED for RO (mislabelled z-proxy)

# Small grid — analogous to the ridge alpha sweep.
FULL_PARAM_GRID = [
    {"num_leaves": 31,  "learning_rate": 0.05, "min_data_in_leaf": 20},
    {"num_leaves": 31,  "learning_rate": 0.1,  "min_data_in_leaf": 20},
    {"num_leaves": 63,  "learning_rate": 0.05, "min_data_in_leaf": 20},
    {"num_leaves": 63,  "learning_rate": 0.05, "min_data_in_leaf": 50},
    {"num_leaves": 127, "learning_rate": 0.05, "min_data_in_leaf": 50},
    {"num_leaves": 127, "learning_rate": 0.03, "min_data_in_leaf": 50},
]
SMOKE_PARAM_GRID = [
    {"num_leaves": 31, "learning_rate": 0.1, "min_data_in_leaf": 20},
]
PARAM_GRID = SMOKE_PARAM_GRID if SMOKE else FULL_PARAM_GRID

BASE_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "n_estimators": 100 if SMOKE else 2000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "n_jobs": -1,
    "random_state": 0,
}
EARLY_STOPPING_ROUNDS = 20 if SMOKE else 50

log(f"Mode: {'SMOKE' if SMOKE else 'FULL'} | "
    f"{len(PARAM_GRID)} config(s) x {N_SPLITS} folds | "
    f"max trees={BASE_PARAMS['n_estimators']}")


# %% Load features + split, attach split, keep train pool only
features = pd.read_csv(FEATURES_CSV)
readability = pd.read_parquet(READABILITY_PARQUET)[["slug", "version", *READABILITY_COLS]]
splits = pd.read_csv(SPLITS_CSV)

features = features.merge(readability, on=["slug", "version"], how="inner")
assert features[READABILITY_COLS].notna().all().all(), "Missing readability values"

feature_cols = [c for c in features.columns if c not in ID_COLS]
log(f"ReaderBench + readability features: {len(feature_cols)} columns across {len(features)} docs")

en = features.merge(splits, on="slug", how="left")
assert en["split"].notna().all(), "Every English slug must be assigned to a split"

train_pool = en[en["split"] == "train"].reset_index(drop=True)
log(f"Train pool: {len(train_pool)} docs across {train_pool['slug'].nunique()} stories")


# %% Grouped k-fold CV across the param grid
def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
        "within_1": float(np.mean(np.abs(y_pred - y_true) <= 1.0)),
    }


def config_id(cfg: dict) -> str:
    return f"nl{cfg['num_leaves']}_lr{cfg['learning_rate']}_mdl{cfg['min_data_in_leaf']}"


X = train_pool[feature_cols].to_numpy()
y = train_pool["grade_level"].to_numpy()
groups = train_pool["slug"].to_numpy()

gkf = GroupKFold(n_splits=N_SPLITS)
folds = list(gkf.split(X, y, groups=groups))

fold_rows = []
importance_rows = []
pred_rows = []
t_start = time.time()
for cfg in PARAM_GRID:
    cid = config_id(cfg)
    log(f"\n=== Config {cid} ===")
    for fold, (tr, va) in enumerate(folds):
        t_fold = time.time()
        params = {**BASE_PARAMS, **cfg}
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X[tr], y[tr],
            eval_set=[(X[va], y[va])],
            eval_metric="mae",
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        y_pred = model.predict(X[va])
        metrics = score(y[va], y_pred)
        log(f"  fold {fold+1}/{N_SPLITS}  best_iter={model.best_iteration_ or model.n_estimators:<4d}  "
            f"mae={metrics['mae']:.4f}  rmse={metrics['rmse']:.4f}  r2={metrics['r2']:+.4f}  "
            f"({time.time() - t_fold:.1f}s)")
        fold_rows.append({
            "config": cid,
            **cfg,
            "fold": fold,
            "best_iteration": int(model.best_iteration_ or model.n_estimators),
            **metrics,
        })
        importance_rows.append({
            "config": cid,
            "fold": fold,
            **dict(zip(feature_cols, model.feature_importances_)),
        })
        val_chunk = train_pool.iloc[va][["slug", "version", "grade_level"]].copy()
        val_chunk["config"] = cid
        val_chunk["fold"] = fold
        val_chunk["pred"] = y_pred
        pred_rows.append(val_chunk)

per_fold = pd.DataFrame(fold_rows).round(4)
importances = pd.DataFrame(importance_rows)
log(f"\nCV done in {time.time() - t_start:.1f}s")


# %% Aggregate per config
metric_cols = ["mae", "rmse", "r2", "within_1"]
summary = (
    per_fold.groupby("config")[metric_cols]
    .agg(["mean", "std"])
    .round(4)
)
log("CV summary per config (mean ± std across folds):")
log(str(summary))

mean_mae = per_fold.groupby("config")["mae"].mean()
best_config_id = mean_mae.idxmin()
best_cfg = next(c for c in PARAM_GRID if config_id(c) == best_config_id)
log(f"\nBest config by mean MAE: {best_config_id}  (mean MAE = {mean_mae.loc[best_config_id]:.4f})")

best_summary = per_fold[per_fold["config"] == best_config_id][metric_cols].agg(["mean", "std"]).round(4)
log("\nBest-config CV summary:")
for col in metric_cols:
    m, s = best_summary.loc["mean", col], best_summary.loc["std", col]
    log(f"  {col:10s} = {m:.4f} ± {s:.4f}")

best_iters = per_fold[per_fold["config"] == best_config_id]["best_iteration"]
mean_best_iter = int(round(best_iters.mean()))
log(f"\nBest-iteration across folds: mean={mean_best_iter}, "
    f"min={int(best_iters.min())}, max={int(best_iters.max())}")

log("\nTop-10 feature importance at best config (averaged across folds, gain proxy = split count):")
best_imp = importances[importances["config"] == best_config_id][feature_cols].mean()
top = best_imp.sort_values(ascending=False).head(10)
log(str(top.round(2)))


# %% Persist (skip in smoke mode to avoid clobbering real outputs)
if SMOKE:
    log("\n[smoke] skipping output writes and test-set evaluation.")
    log("[smoke] If you saw per-fold lines + a summary above, the pipeline works.")
    sys.exit(0)

suffix = "" if LANG == "en" else f"_{LANG}"
pd.concat(pred_rows, ignore_index=True).to_parquet(
    OUT_DIR / f"cv_lgbm_readerbench{suffix}_predictions.parquet", index=False
)
per_fold.to_csv(OUT_DIR / f"cv_lgbm_readerbench{suffix}_per_fold.csv", index=False)
importances.to_csv(OUT_DIR / f"cv_lgbm_readerbench{suffix}_importances.csv", index=False)


# %% Held-out test-set evaluation: refit best config on full train pool
test_pool = en[en["split"] == "test"].reset_index(drop=True)
assert set(train_pool["slug"]).isdisjoint(set(test_pool["slug"])), "Story leakage!"
log(f"\nTest pool: {len(test_pool)} docs across {test_pool['slug'].nunique()} stories")

X_tr = train_pool[feature_cols].to_numpy()
X_te = test_pool[feature_cols].to_numpy()
y_tr = train_pool["grade_level"].to_numpy()
y_te = test_pool["grade_level"].to_numpy()

# Use mean best_iteration from CV as the fixed n_estimators for the final fit
# (no val set available without leaking from test).
final_params = {**BASE_PARAMS, **best_cfg, "n_estimators": mean_best_iter}
final_model = lgb.LGBMRegressor(**final_params)
final_model.fit(X_tr, y_tr)
y_pred_te = final_model.predict(X_te)

test_metrics = score(y_te, y_pred_te)
log(f"\nLightGBM ({best_config_id}, n_estimators={mean_best_iter}) — held-out test metrics:")
for k, v in test_metrics.items():
    log(f"  {k:10s} = {v:.4f}")

test_results = pd.DataFrame([{
    "model": "lgbm_readerbench",
    "config": best_config_id,
    **best_cfg,
    "n_estimators": mean_best_iter,
    "n": len(y_te),
    **test_metrics,
}]).round(4)
test_results.to_csv(OUT_DIR / f"test_eval_lgbm_readerbench{suffix}_results.csv", index=False)

test_pred = test_pool[["slug", "version", "grade_level"]].copy()
test_pred["model"] = "lgbm_readerbench"
test_pred["config"] = best_config_id
test_pred["pred"] = y_pred_te
test_pred.to_parquet(OUT_DIR / f"test_eval_lgbm_readerbench{suffix}_predictions.parquet", index=False)

# %%
