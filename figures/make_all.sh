#!/bin/bash
# All figures of the paper, written to figures/out/.
set -e
cd "$(dirname "$0")"
for f in fig_results fig_mechanism fig_confidence fig_oracle fig_allocation fig_random_libraries; do
  python "$f.py"
done
