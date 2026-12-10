"""Uniform independent actions on the primary evaluation layouts."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent / "spread-baseline"))
from evaluate import MPEEnv, evaluate, get_config, parse_args
from replay import measure


class UniformActor:
    def __init__(self, rng, actions):
        self.rng = rng
        self.actions = actions

    def __call__(self, obs, hidden, masks, deterministic):
        choices = self.rng.integers(self.actions, size=(len(obs), 1))
        return torch.from_numpy(choices), None, hidden


args = parse_args(["--num_agents", "3", "--episode_length", "25"], get_config())
env = MPEEnv(args)
rows = []
for repeat in range(1, 6):
    for layout in range(91001, 91065):
        actor = UniformActor(np.random.default_rng([repeat, layout]), env.action_space[0].n)
        reward, _, overlaps = evaluate(actor, env, args, layout)
        coverage, distance = measure(env.world)
        rows.append([repeat, layout, coverage, distance, reward, overlaps])
env.close()
data = pd.DataFrame(rows, columns=["repeat", "layout", "coverage", "distance", "return", "pair_overlaps"])
data.to_csv(out / "uniform-random.csv", index=False)
print(data.iloc[:, 2:].mean())
