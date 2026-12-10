"""Reproduce secondary summaries from the archived post-action trajectories."""
from pathlib import Path
import pandas as pd

data = pd.read_csv(Path(__file__).with_name("trajectory.csv.gz"))
assert len(data) == 32000 and not data.duplicated(["arm","seed","mode","layout","step"]).any()
endpoint = data[data.step == 25]
print(endpoint.groupby(["mode","arm","seed"]).coverage.mean().unstack("arm"))
print(endpoint.groupby(["mode","arm"]).coverage.mean())
ever = data.groupby(["mode","arm","seed","layout"]).coverage.max() > 0
print(ever.groupby(["mode","arm"]).mean())
greedy = data.query("mode == 'greedy' and arm == 'shaped'").copy()
greedy["previous"] = greedy.groupby(["seed","layout"]).distance.shift()
interior = greedy.query("1 < step < 25")
print("Interior |bonus|, |reward| and terminal bonus:",
      (interior.previous - .99 * interior.distance).abs().mean(),
      interior.reward.abs().mean(), greedy.loc[greedy.step == 25,"previous"].mean())
