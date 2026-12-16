from .environment import MultiAgentEnv
from .scenarios import load


def MPEEnv(args, matching_shaping=False):
    '''
    Creates a MultiAgentEnv object as env. This can be used similar to a gym
    environment by calling env.reset() and env.step().
    Use env.render() to view the environment on the screen.

    Input:
        scenario_name   :   name of the scenario from ./scenarios/ to be Returns
                            (without the .py extension)
        benchmark       :   whether you want to produce benchmarking data
                            (usually only done during evaluation)

    Some useful env properties (see environment.py):
        .observation_space  :   Returns the observation space for each agent
        .action_space       :   Returns the action space for each agent
        .n                  :   Returns the number of Agents
    '''

    # load scenario from script
    scenario = load(args.scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world(args)
    # create multiagent environment
    env_class = MultiAgentEnv
    if matching_shaping:
        from .matching import MatchingSpreadEnv
        if args.scenario_name != "simple_spread" or (args.num_agents, args.num_landmarks) != (3, 3):
            raise ValueError("Matching shaping requires three-agent, three-landmark Simple Spread")
        env_class = MatchingSpreadEnv
    env = env_class(world, scenario.reset_world,
                        scenario.reward, scenario.observation, scenario.info)

    if matching_shaping:
        env.gamma = args.gamma
        env.mode = getattr(args, "potential_mode", "assignment")
    return env
