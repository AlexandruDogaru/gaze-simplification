"""Retrain LightGBM grade-level regressor on the FULL English Newsela pool and save the booster.

Mirrors cv_lgbm_readerbench.py training logic. Uses the best CV config
(nl63_lr0.05_mdl20, mean best_iter ~ 110) and fits on all docs (train + test).
Saves the booster, the feature column order, and a small training report.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
NX_OUT = REPO / "newsela_exploration" / "outputs"
RB_CSV = REPO / "readerbench" / "outputs" / "en_all_readerbench_clean.csv"
READ_PQ = NX_OUT / "features_en_readability.parquet"
SPLITS_CSV = NX_OUT / "splits_en_80_20.csv"

OUT_DIR = REPO / "simplification_eval_nemotron" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ID_COLS = ["filename", "slug", "version", "grade_level"]
READABILITY_COLS = [
    "gunning_fog", "smog_index", "fkgl", "fre",
    "avg_word_len", "avg_sent_len", "mean_zipf", "mtld",
]

BEST_CFG = {"num_leaves": 63, "learning_rate": 0.05, "min_data_in_leaf": 20}
N_ESTIMATORS = 110  # mean best_iteration from CV

BASE_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "n_jobs": -1,
    "random_state": 0,
}


def main() -> None:
    features = pd.read_csv(RB_CSV)
    readability = pd.read_parquet(READ_PQ)[["slug", "version", *READABILITY_COLS]]
    features = features.merge(readability, on=["slug", "version"], how="inner")
    assert features[READABILITY_COLS].notna().all().all(), "Missing readability values"

    feature_cols = [c for c in features.columns if c not in ID_COLS]
    print(f"Features: {len(feature_cols)} cols  |  docs: {len(features)}  |  stories: {features['slug'].nunique()}")

    # Sanity check split coverage so we know we're training on the full English pool.
    splits = pd.read_csv(SPLITS_CSV)
    en = features.merge(splits, on="slug", how="left")
    assert en["split"].notna().all(), "Every slug should have a split tag"
    print(f"  train rows: {(en['split']=='train').sum()}  test rows: {(en['split']=='test').sum()}")

    X = features[feature_cols].to_numpy()
    y = features["grade_level"].to_numpy()

    params = {**BASE_PARAMS, **BEST_CFG, "n_estimators": N_ESTIMATORS}
    model = lgb.LGBMRegressor(**params)
    model.fit(X, y)

    booster_path = OUT_DIR / "lgbm_grade_level_en.txt"
    model.booster_.save_model(str(booster_path))
    print(f"\nSaved booster -> {booster_path}")

    feat_path = OUT_DIR / "lgbm_grade_level_en.features.json"
    feat_path.write_text(json.dumps({
        "feature_cols": feature_cols,
        "readability_cols": READABILITY_COLS,
        "config": BEST_CFG,
        "n_estimators": N_ESTIMATORS,
        "n_features": len(feature_cols),
        "n_train_docs": int(len(features)),
        "n_train_stories": int(features["slug"].nunique()),
    }, indent=2))
    print(f"Saved feature spec -> {feat_path}")

    # Quick in-sample sanity (NOT a generalization estimate — see CV file for that).
    y_pred = model.predict(X)
    mae = float(np.mean(np.abs(y_pred - y)))
    print(f"\nIn-sample MAE = {mae:.4f}  (CV mean MAE from per_fold was 0.2871)")


if __name__ == "__main__":
    main()
