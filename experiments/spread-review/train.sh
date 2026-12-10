#!/usr/bin/env bash
# Run from the repository root with the coursework environment activated.
set -euo pipefail
export PYTHONPATH=.
for condition in baseline shaped; do
  seeds=(6 7 8 9 10)
  prefix=spread
  flags=()
  if [[ $condition == shaped ]]; then
    seeds=(6 7 8 9 10)
    prefix=shaped
    flags=(--matching_shaping)
  fi
  for seed in "${seeds[@]}"; do
    log="experiments/spread-review/$condition-$seed.log"
    { time python -u onpolicy/scripts/train/train_mpe.py \
    --env_name MPE --scenario_name simple_spread --algorithm_name rmappo \
    --experiment_name "$prefix-20k-seed-$seed" --seed "$seed" --num_agents 3 --num_landmarks 3 \
    --n_rollout_threads 8 --n_training_threads 1 --episode_length 25 --num_env_steps 20000 \
    --num_mini_batch 1 --ppo_epoch 10 --use_ReLU --gain 0.01 --lr 7e-4 --critic_lr 7e-4 \
    --log_interval 1 --cuda --use_wandb "${flags[@]}"
    } > "$log" 2>&1
  done
done
