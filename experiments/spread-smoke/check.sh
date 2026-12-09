set -o pipefail
{ time -p env MPLCONFIGDIR=/workspace/work/matplotlib PYTHONPATH=. ../work/venv/bin/python -u onpolicy/scripts/train/train_mpe.py \
  --env_name MPE --scenario_name simple_spread \
  --algorithm_name rmappo --experiment_name spread-smoke \
  --num_agents 3 --num_landmarks 3 --seed 1 \
  --n_rollout_threads 1 --n_training_threads 1 \
  --episode_length 25 --num_env_steps 25 \
  --num_mini_batch 1 --ppo_epoch 10 --use_ReLU \
  --gain 0.01 --lr 7e-4 --critic_lr 7e-4 \
  --log_interval 1 --cuda --use_wandb
} 2>&1 | tee ../work/spread-smoke.log
