# Matched Simple Spread experiment

The design and seed-count amendment precede training in [the experiment plan](../../EXPERIMENT_PLAN.md). This directory contains the opt-in shaping checks, seven training logs, and the original-reward evaluation of ten final actors. Baseline seeds 1–3 come from the earlier baseline experiment. The runner archives its actor, critic and TensorBoard files under `onpolicy/scripts/results/MPE/simple_spread/rmappo/{spread,shaped}-20k-seed-N/run1/`.

From the repository root in the pinned coursework environment:

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
python experiments/spread-shaping/check.py
python experiments/spread-shaping/compare.py
python experiments/spread-shaping/plot.py
```

To repeat training, use `bash experiments/spread-shaping/train.sh`. The upstream runner increments run directories on later launches. The evaluator reads the archived run1 directories. To evaluate a retraining, select the corresponding new run directories.

Coverage is the maximum number of distinct agent–landmark pairs separated by less than 0.1 at the final step. Distance is the minimum total distance across the six full assignments. Each pair overlap is counted once per unordered agent pair per step. Original return is the sum of the shared reward received by one agent over 25 steps. Episode results are averaged over layouts within each training seed before computing shaped-minus-baseline differences. Run `plot.py` to regenerate the paired coverage figure.
