"""Evaluate from the repo root. Supply a seed and the final actor.pt path."""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor
from onpolicy.config import get_config
from onpolicy.envs.mpe.MPE_env import MPEEnv
from onpolicy.scripts.train.train_mpe import parse_args


@torch.inference_mode()
def evaluate(actor, env, args, layout, observe=None):
    env.seed(layout)
    obs = np.asarray(env.reset())
    hidden = np.zeros((env.n, args.recurrent_N, args.hidden_size), dtype=np.float32)
    masks = np.ones((env.n, 1), dtype=np.float32)
    episode_return = 0.0
    collisions = 0
    for _ in range(args.episode_length):
        actions, _, hidden = actor(obs, hidden, masks, deterministic=True)
        joint_action = np.eye(env.action_space[0].n)[actions.flatten().numpy()]
        observations, rewards, _, _ = env.step(joint_action)
        obs = np.asarray(observations)
        if observe is not None:
            observe(env.world)
        episode_return += rewards[0][0]  # All agents receive the same team reward.
        for a, b in itertools.combinations(env.world.agents, 2):
            collisions += int(np.linalg.norm(a.state.p_pos - b.state.p_pos) < a.size + b.size)
    covered = sum(
        any(np.linalg.norm(a.state.p_pos - landmark.state.p_pos) < 0.1 for a in env.world.agents)
        for landmark in env.world.landmarks
    )
    return episode_return, covered, collisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("checkpoint", type=Path)
    run = parser.parse_args()
    args = parse_args(["--algorithm_name", "rmappo", "--scenario_name", "simple_spread",
                       "--num_agents", "3", "--num_landmarks", "3", "--episode_length", "25",
                       "--use_ReLU", "--gain", "0.01"], get_config())
    args.use_recurrent_policy = True
    torch.set_num_threads(1)
    torch.manual_seed(run.seed)
    env = MPEEnv(args)
    actor = R_Actor(args, env.observation_space[0], env.action_space[0]).eval()
    writer = csv.writer(sys.stdout)
    writer.writerow(["seed", "steps", "layout", "return", "landmarks_covered", "pair_collisions"])
    for steps in (0, 20000):
        if steps:
            actor.load_state_dict(torch.load(run.checkpoint, map_location="cpu", weights_only=True))
        for layout in range(90001, 90033):
            writer.writerow([run.seed, steps, layout, *evaluate(actor, env, args, layout)])
    env.close()


if __name__ == "__main__":
    main()
