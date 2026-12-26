#!/usr/bin/env bash
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Launch 4 parallel ReaderBench worker processes over the ro_all split.
# Each worker writes to outputs/ro_all_readerbench.shard{i}of4.csv (resumable).
# When all 4 finish, run:
#   ./.venv/bin/python run_readerbench.py --merge ./outputs/ro_all_readerbench.csv
set -euo pipefail

cd "$(dirname "$0")"

INPUT="$REPO_ROOT/newsela_exploration/splits_with_5v/ro_all"
OUT="./outputs/ro_all_readerbench.csv"
WORKERS=4
CHECKPOINT=10

mkdir -p ./outputs ./logs

PIDS=()
for i in $(seq 0 $((WORKERS - 1))); do
  nohup ./.venv/bin/python -u run_readerbench.py \
    --lang ro \
    --input "$INPUT" \
    --out   "$OUT" \
    --workers "$WORKERS" --worker-id "$i" --checkpoint "$CHECKPOINT" \
    > "./logs/worker_ro_$i.log" 2>&1 &
  PID=$!
  PIDS+=("$PID")
  echo "worker $i -> PID $PID  (log: ./logs/worker_ro_$i.log)"
done

echo ""
echo "All ${WORKERS} workers launched."
echo "PIDs: ${PIDS[*]}"
echo ""
echo "Monitor:    tail -f ./logs/worker_ro_0.log"
echo "Kill all:   kill ${PIDS[*]}"
echo "When done:  ./.venv/bin/python run_readerbench.py --merge $OUT"
