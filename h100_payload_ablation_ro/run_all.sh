#!/usr/bin/env bash
# Matched-budget selection ablation: run every arm over the stored drafts.
#
#   ./run_all.sh pilot    # 25 docs, ~10 min total  -- check direction first
#   ./run_all.sh full     # 200 docs, all arms
#
# Arms are resumable: re-running skips slugs already in the output JSONL,
# so an interrupted run is continued by just issuing the same command.
set -euo pipefail

MODE="${1:-pilot}"
PY="${PY:-python}"
DRAFTS="${DRAFTS:-drafts/drafts_ro_200.jsonl}"

case "$MODE" in
  pilot) LIMIT=25;  OUT=results_pilot ;;
  full)  LIMIT=0;   OUT=results ;;
  *) echo "usage: $0 [pilot|full]" >&2; exit 1 ;;
esac

LIMIT_ARG=()
[ "$LIMIT" -gt 0 ] && LIMIT_ARG=(--limit "$LIMIT")

mkdir -p "$OUT"
echo "=== mode=$MODE  out=$OUT  drafts=$DRAFTS ==="

# All selector arms, plus the unguided second LM pass below.
# Order matters only for reading the log: rr and random first, because their
# comparison is the one the reviewers actually asked about.
for SEL in rr random freq surprisal fkgl length fprt; do
  echo ""
  echo "--- selector: $SEL ---"
  "$PY" run_ablation.py --selector "$SEL" \
      --drafts "$DRAFTS" --out-dir "$OUT" "${LIMIT_ARG[@]}"
done

echo ""
echo "--- unguided whole-draft second pass (reviewer 2 control) ---"
"$PY" run_ablation.py --whole-draft \
    --drafts "$DRAFTS" --out-dir "$OUT" "${LIMIT_ARG[@]}"

echo ""
echo "=== all arms done; scoring ==="
"$PY" score_ablation.py --results "$OUT" --lang ro \
    --out "$OUT/ablation_table.csv" | tee "$OUT/ablation_report.txt"

echo ""
echo "Wrote $OUT/ablation_table.csv and $OUT/ablation_report.txt"
