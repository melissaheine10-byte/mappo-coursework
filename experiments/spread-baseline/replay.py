"""Replay archived final actors. Run with PYTHONPATH=. from the repository root."""
import csv
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from evaluate import MPEEnv, R_Actor, evaluate, get_config, parse_args

OUT = Path(__file__).resolve().parent
ASSIGNMENTS = list(permutations(range(3)))


def measure(world):
    agents = np.array([a.state.p_pos for a in world.agents])
    landmarks = np.array([l.state.p_pos for l in world.landmarks])
    distances = np.linalg.norm(agents[:, None] - landmarks, axis=2)
    assignments = distances[np.arange(3), ASSIGNMENTS]
    return int((assignments < 0.1).sum(axis=1).max()), float(assignments.sum(axis=1).min())


def main():
    torch.set_num_threads(1)
    args = parse_args(["--scenario_name", "simple_spread", "--algorithm_name", "rmappo",
                       "--num_agents", "3", "--num_landmarks", "3", "--episode_length", "25",
                       "--use_ReLU", "--gain", "0.01"], get_config())
    args.use_recurrent_policy = True
    with (OUT / "replay.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["seed", "layout", "step", "matched_landmarks", "matching_distance"])
        for seed in (1, 2, 3):
            env = MPEEnv(args)
            actor = R_Actor(args, env.observation_space[0], env.action_space[0]).eval()
            checkpoint = Path("onpolicy/scripts/results/MPE/simple_spread/rmappo") / f"spread-20k-seed-{seed}/run1/models/actor.pt"
            actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            with (OUT / f"eval-seed-{seed}.csv").open() as source:
                for row in csv.DictReader(source):
                    if int(row["steps"]) != 20000:
                        continue
                    layout = int(row["layout"])
                    trajectory = []
                    reward, covered, overlaps = evaluate(actor, env, args, layout,
                                                          lambda w: trajectory.append(measure(w)))
                    np.testing.assert_allclose(reward, float(row["return"]), atol=1e-7, rtol=0)
                    assert (covered, overlaps) == (int(row["landmarks_covered"]), int(row["pair_collisions"]))
                    for step, metrics in enumerate(trajectory, start=1):
                        writer.writerow([seed, layout, step, *metrics])
            env.close()


if __name__ == "__main__":
    main()
