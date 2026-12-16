#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
base=experiments/duration
exec 9>"$base/.lock"
flock -n 9 || exit 1
for seed in {11..15}; do
  for arm in baseline assignment nearest; do
    dest=$base/runs/$seed/$arm
    mkdir -p "$dest"
    if [[ ! -e "$dest/trained" ]]; then
      { date -u; time python -u "$base/train.py" "$arm" "$seed"; } >> "$dest/train.log" 2>&1
      touch "$dest/trained"
    fi
    python "$base/evaluate_duration.py" "$arm" "$seed"
  done
done
python "$base/report.py"
