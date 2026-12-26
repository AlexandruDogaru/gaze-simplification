#!/usr/bin/env bash
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Launch 4 parallel ReaderBench worker processes over the en_all split.
# Each worker writes to outputs/en_all_readerbench.shard{i}of4.csv (resumable).
# When all 4 finish, run:
#   ./.venv/bin/python run_readerbench.py --merge ./outputs/en_all_readerbench.csv
set -euo pipefail

cd "$(dirname "$0")"

INPUT="$REPO_ROOT/newsela_exploration/splits_with_5v/en_all"
OUT="./outputs/en_all_readerbench.csv"
WORKERS=4
CHECKPOINT=10

mkdir -p ./outputs ./logs

PIDS=()
for i in $(seq 0 $((WORKERS - 1))); do
  nohup ./.venv/bin/python -u run_readerbench.py \
    --input "$INPUT" \
    --out   "$OUT" \
    --workers "$WORKERS" --worker-id "$i" --checkpoint "$CHECKPOINT" \
    > "./logs/worker_$i.log" 2>&1 &
  PID=$!
  PIDS+=("$PID")
  echo "worker $i -> PID $PID  (log: ./logs/worker_$i.log)"
done

echo ""
echo "All ${WORKERS} workers launched."
echo "PIDs: ${PIDS[*]}"
echo ""
echo "Monitor:    tail -f ./logs/worker_0.log"
echo "Kill all:   kill ${PIDS[*]}"
echo "When done:  ./.venv/bin/python run_readerbench.py --merge $OUT"
