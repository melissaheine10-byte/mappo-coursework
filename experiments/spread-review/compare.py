"""From repo root: PYTHONPATH=. python experiments/spread-shaping/compare.py"""
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "spread-baseline"))
from evaluate import MPEEnv, R_Actor, evaluate, get_config, parse_args
from replay import measure

ROOT = Path("onpolicy/scripts/results/MPE/simple_spread/rmappo")
METRICS = ["coverage", "distance", "return", "pair_overlaps"]


def main():
    args = parse_args(["--scenario_name", "simple_spread", "--algorithm_name", "rmappo",
                       "--num_agents", "3", "--num_landmarks", "3", "--episode_length", "25",
                       "--use_ReLU", "--gain", "0.01"], get_config())
    args.use_recurrent_policy = True
    torch.set_num_threads(1)
    records = []
    for condition, prefix in [("baseline", "spread"), ("shaped", "shaped")]:
        for seed in range(6, 11):
            env = MPEEnv(args)  # Both arms scored on the original reward.
            actor = R_Actor(args, env.observation_space[0], env.action_space[0]).eval()
            run = ROOT / f"{prefix}-20k-seed-{seed}" / "run1"
            logs = json.loads((run / "logs/summary.json").read_text())
            curve, = [v for k, v in logs.items() if k.endswith("/average_episode_rewards")]
            assert [point[1] for point in curve] == list(range(200, 20001, 200))
            actor.load_state_dict(torch.load(run / "models/actor.pt", map_location="cpu", weights_only=True))
            for layout in range(91001, 91065):
                reward, _, overlaps = evaluate(actor, env, args, layout)
                coverage, distance = measure(env.world)
                records.append((condition, seed, layout, coverage, distance, reward, overlaps))
            env.close()
    df = pd.DataFrame(records, columns=["condition", "seed", "layout", *METRICS])
    assert len(df) == 640 and not df.duplicated(["condition", "seed", "layout"]).any()
    assert np.isfinite(df[METRICS]).all().all()
    df.to_csv(OUT / "episodes.csv", index=False)
    means = df.groupby(["condition", "seed"])[METRICS].mean()
    means.to_csv(OUT / "seed-means.csv")
    delta = means.loc["shaped"] - means.loc["baseline"]
    delta.to_csv(OUT / "paired-differences.csv")
    print(means, delta, means.groupby(level=0).mean(), delta.agg(["mean", "std"]), sep="\n")


if __name__ == "__main__":
    main()
