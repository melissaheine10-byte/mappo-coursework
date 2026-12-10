"""Run from the repository root with PYTHONPATH=."""
from types import SimpleNamespace

import numpy as np

from onpolicy.envs.mpe.MPE_env import MPEEnv
from onpolicy.envs.mpe.matching import potential

args = SimpleNamespace(scenario_name="simple_spread", num_agents=3, num_landmarks=3,
                       episode_length=25, gamma=0.99)
baseline = MPEEnv(args)
shaped = MPEEnv(args, matching_shaping=True)
for agent, x in zip(shaped.world.agents, [0, 2, 4]):
    agent.state.p_pos = np.array([x, 0.0])
for landmark, x in zip(shaped.world.landmarks, [0, 0.05, 4]):
    landmark.state.p_pos = np.array([x, 0.0])
# Only the agent at zero can reach the two nearby landmarks. Second assignment costs 1.95.
for _ in range(3):
    np.testing.assert_allclose(potential(shaped.world), -1.95)
    shaped.world.agents.reverse()
    shaped.world.landmarks[:] = shaped.world.landmarks[1:] + shaped.world.landmarks[:1]

# Fresh paired environments to exercise the complete shared-reward and terminal paths.
shaped = MPEEnv(args, matching_shaping=True)
for env in [baseline, shaped]:
    env.seed(742)
    env.reset()
initial = potential(shaped.world)
total = 0.0
for t in range(25):
    previous = potential(shaped.world)
    actions = np.eye(5)[[(t + i) % 5 for i in range(3)]]
    obs, raw, done, _ = baseline.step(actions.copy())
    other, rewards, flags, _ = shaped.step(actions.copy())
    np.testing.assert_allclose(obs, other)
    assert done == flags and all(flags) == (t == 24)
    expected = args.gamma * (0 if all(flags) else potential(shaped.world)) - previous
    observed = np.asarray(rewards) - np.asarray(raw)
    np.testing.assert_allclose(observed, expected, atol=1e-10)
    total += args.gamma ** t * observed[0, 0]
np.testing.assert_allclose(total, -initial)
print("Passed ambiguous assignment, permutation, single team bonus, terminal and telescoping checks.")
