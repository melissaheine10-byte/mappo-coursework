from itertools import permutations

import numpy as np

from .environment import MultiAgentEnv


ASSIGNMENTS = np.array(list(permutations(range(3))))


def potential(world):
    agents = np.array([a.state.p_pos for a in world.agents])
    landmarks = np.array([l.state.p_pos for l in world.landmarks])
    distances = np.linalg.norm(agents[:, None] - landmarks, axis=2)
    return -distances[np.arange(3), ASSIGNMENTS].sum(axis=1).min()


class MatchingSpreadEnv(MultiAgentEnv):
    def step(self, actions):
        previous = potential(self.world)
        obs, rewards, done, info = super().step(actions)
        following = 0.0 if all(done) else potential(self.world)
        bonus = self.gamma * following - previous
        return obs, [[reward[0] + bonus] for reward in rewards], done, info
