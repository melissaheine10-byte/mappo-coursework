"""Run from the repository root after evaluation to export the curves and plot."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parent
root = Path("onpolicy/scripts/results/MPE/simple_spread/rmappo")
records = []
for seed in (1, 2, 3):
    summary = json.loads((root / f"spread-20k-seed-{seed}/run1/logs/summary.json").read_text())
    values, = [v for k, v in summary.items() if k.endswith("/average_episode_rewards")]
    assert [step for _, step, _ in values] == list(range(200, 20001, 200))
    records.extend((seed, step, reward) for _, step, reward in values)
training = pd.DataFrame(records, columns=["seed", "steps", "return"])
training.to_csv(out / "training.csv", index=False)
fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
for seed, series in training.groupby("seed"):
    ax.plot(series.steps, series["return"].rolling(10, min_periods=1).mean(), label=f"Seed {seed}")
ax.set(xlabel="Training environment steps", ylabel="Mean episode return",
       title="Simple Spread · 10-update trailing mean")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.23)
fig.savefig(out / "training.png", dpi=160)
evaluation = pd.concat([pd.read_csv(out / f"eval-seed-{s}.csv") for s in (1, 2, 3)])
assert len(evaluation) == 192 and not evaluation.duplicated(["seed", "steps", "layout"]).any()
metrics = ["return", "landmarks_covered", "pair_collisions"]
means = evaluation.groupby(["seed", "steps"])[metrics].mean()
means.to_csv(out / "evaluation-summary.csv")
print(means.round(3))
print(means.groupby("steps").agg(["mean", "std"]).round(3))
print(training.groupby("seed").head(10).groupby("seed")["return"].mean())
print(training.groupby("seed").tail(10).groupby("seed")["return"].mean())
