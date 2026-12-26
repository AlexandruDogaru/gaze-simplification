#!/bin/bash
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Romanian grade-prediction regressions: linear + ridge + lightgbm.
# Reuses the existing --lang-aware scripts in newsela_exploration/ (no
# duplication) and collects their outputs here under ro_chapter/regressions/.
#
# Models:
#   linear  -> cv_readability.py        (LinearRegression on FKGL+LEMI+surface)
#   ridge   -> cv_ridge_readerbench.py  (Ridge on full ReaderBench-RO features)
#   lgbm    -> cv_lgbm_readerbench.py   (LightGBM on full ReaderBench-RO features)
#
# Metrics reported per model: MAE, RMSE, R2, within_1 (grade-levels).
# Data: Google-translated RO Newsela (1840 articles x 5 levels); grades
#       inherited from the English originals (articles_metadata.csv).
set -e
REPO=$REPO_ROOT
PY=$REPO/.venv/bin/python
NE=$REPO/newsela_exploration
OUT=$REPO/ro_chapter/regressions/outputs
mkdir -p "$OUT"

echo "=== [1/3] LINEAR (readability features: FKGL + LEMI + surface) ==="
$PY "$NE/cv_readability.py" --lang ro 2>&1 | tee "$OUT/linear_ro.log"

echo; echo "=== [2/3] RIDGE (full ReaderBench-RO features) ==="
$PY "$NE/cv_ridge_readerbench.py" --lang ro 2>&1 | tee "$OUT/ridge_ro.log"

echo; echo "=== [3/3] LIGHTGBM (full ReaderBench-RO features) ==="
$PY "$NE/cv_lgbm_readerbench.py" --lang ro 2>&1 | tee "$OUT/lgbm_ro.log"

echo; echo "=== collecting results ==="
$PY "$REPO/ro_chapter/regressions/collect_results.py"
