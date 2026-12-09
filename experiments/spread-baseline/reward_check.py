from types import SimpleNamespace
import numpy as np
from onpolicy.envs.mpe.scenarios.simple_spread import Scenario

scenario = Scenario()
world = scenario.make_world(SimpleNamespace(num_agents=3, num_landmarks=3, episode_length=25))
for i, (agent, landmark) in enumerate(zip(world.agents, world.landmarks)):
    agent.state.p_pos = landmark.state.p_pos = np.array([0.5 * i, 0.0])
rewards = [scenario.reward(agent, world) for agent in world.agents]
assert world.collaborative and rewards == [-1, -1, -1]
print(rewards, "team reward per step", sum(rewards))
