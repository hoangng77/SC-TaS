#!/bin/bash
# Progress of each study:  bash status.sh
cd "$(dirname "$0")" && source ./env.sh
for k in cmp alpha rank; do
  total=$(wc -l < "$OUT/tasks/tasks_$k.jsonl" 2>/dev/null || echo 0)
  done_=$(ls "$OUT/results/$k" 2>/dev/null | grep -c '\.json$' || true)
  echo "$k: $done_ / $total"
done
