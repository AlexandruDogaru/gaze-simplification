"""Retrain the RO grade-level LightGBM on the FULL Romanian pool, WITHOUT lemi.

Lemi-free counterpart of retrain_lgbm_ro.py. The repo's "lemi" feature was a
z-scored surface proxy (mislabelled; the real Chitez et al. 2024 LEMI formula is
unreleased), so it is dropped from the readability block per the decision to use
FKGL-RO + Gunning Fog + SMOG as the Romanian readability axis. This matches
cv_lgbm_readerbench.py --lang ro (READABILITY_COLS = EN_READABILITY_COLS), whose
held-out test result is R^2 = 0.960 / 94.0% within-1 (the number the thesis reports).

Saves:
  models/lgbm_grade_level_ro_nolemi.txt           LightGBM booster
  models/lgbm_grade_level_ro_nolemi.features.json feature-column order + config
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
NX_OUT = REPO / "newsela_exploration" / "outputs"
RB_CSV = REPO / "readerbench" / "outputs" / "ro_all_readerbench_clean.csv"
READ_PQ = NX_OUT / "features_ro_readability.parquet"
SPLITS_CSV = NX_OUT / "splits_en_80_20.csv"  # slug-keyed; shared across langs

OUT_DIR = REPO / "simplification_eval_nemotron" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ID_COLS = ["filename", "slug", "version", "grade_level"]
# lemi DROPPED (was a mislabelled z-proxy). Same 8 readability cols as EN.
READABILITY_COLS = [
    "gunning_fog", "smog_index", "fkgl", "fre",
    "avg_word_len", "avg_sent_len", "mean_zipf", "mtld",
]

BEST_CFG = {"num_leaves": 63, "learning_rate": 0.05, "min_data_in_leaf": 20}
N_ESTIMATORS = 114  # mean best_iteration from RO CV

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
    print(f"Features: {len(feature_cols)} cols (lemi-free)  |  docs: {len(features)}  |  "
          f"stories: {features['slug'].nunique()}")
    assert not any("lemi" in c.lower() for c in feature_cols), "lemi leaked into features!"

    splits = pd.read_csv(SPLITS_CSV)
    ro = features.merge(splits, on="slug", how="left")
    assert ro["split"].notna().all(), "Every slug should have a split tag"
    print(f"  train rows: {(ro['split']=='train').sum()}  test rows: {(ro['split']=='test').sum()}")

    # Held-out check first (train-only fit, test eval) so we can confirm the
    # exported model reproduces the chapter's R^2 = 0.960 before refitting on all.
    from sklearn.metrics import r2_score
    tr = ro[ro["split"] == "train"]
    te = ro[ro["split"] == "test"]
    params_chk = {**BASE_PARAMS, **BEST_CFG, "n_estimators": N_ESTIMATORS}
    m_chk = lgb.LGBMRegressor(**params_chk).fit(tr[feature_cols].to_numpy(),
                                                 tr["grade_level"].to_numpy())
    yp = m_chk.predict(te[feature_cols].to_numpy())
    yt = te["grade_level"].to_numpy()
    r2 = r2_score(yt, yp)
    w1 = float(np.mean(np.abs(yp - yt) <= 1.0))
    print(f"  held-out (train-fit): R^2={r2:.4f}  within-1={w1:.4f}  (chapter: 0.960 / 0.940)")

    # Final model: refit on ALL docs (train+test), as the deployed grade instrument.
    X = features[feature_cols].to_numpy()
    y = features["grade_level"].to_numpy()
    model = lgb.LGBMRegressor(**{**BASE_PARAMS, **BEST_CFG, "n_estimators": N_ESTIMATORS})
    model.fit(X, y)

    booster_path = OUT_DIR / "lgbm_grade_level_ro_nolemi.txt"
    model.booster_.save_model(str(booster_path))
    print(f"\nSaved booster -> {booster_path}")

    feat_path = OUT_DIR / "lgbm_grade_level_ro_nolemi.features.json"
    feat_path.write_text(json.dumps({
        "lang": "ro",
        "feature_cols": feature_cols,
        "readability_cols": READABILITY_COLS,
        "config": BEST_CFG,
        "n_estimators": N_ESTIMATORS,
        "n_features": len(feature_cols),
        "n_train_docs": int(len(features)),
        "n_train_stories": int(features["slug"].nunique()),
        "heldout_r2": round(r2, 4),
        "heldout_within1": round(w1, 4),
    }, indent=2))
    print(f"Saved feature spec -> {feat_path}")

    y_pred = model.predict(X)
    mae = float(np.mean(np.abs(y_pred - y)))
    print(f"\nIn-sample MAE = {mae:.4f}")


if __name__ == "__main__":
    main()
