"""Score immutable checkpoints on the original reward and a fixed layout panel."""
import sys
import pandas as pd
from train import ROOT, STEPS, config, torch, np
from onpolicy.envs.mpe.MPE_env import MPEEnv
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor

sys.path.insert(0, str(ROOT.parent/'spread-baseline'))
from replay import measure
from evaluate import evaluate


def score(arm, seed, steps=STEPS, layouts=range(92001,92257)):
    dest = ROOT/'runs'/str(seed)/arm
    args = config('baseline', seed)
    torch.set_num_threads(1)
    env = MPEEnv(args)
    actor = R_Actor(args, env.observation_space[0], env.action_space[0]).eval()
    rows, paths = [], []
    for n in steps:
        actor.load_state_dict(torch.load(dest/f'{n}.pt', map_location='cpu', weights_only=True)['actor'])
        for layout in layouts:
            track = seed == 11 and n == 500000 and layout <= 92003
            def record(world):
                paths.append([arm, layout, len(paths)%25+1,
                              *np.array([e.state.p_pos for e in world.entities]).flatten()])
            reward, _, overlaps = evaluate(actor,env,args,layout,record if track else None)
            coverage, distance = measure(env.world)
            rows.append([seed,arm,n,layout,coverage,distance,reward,overlaps])
    env.close()
    return pd.DataFrame(rows,columns='seed arm steps layout coverage distance return overlaps'.split()),paths


if __name__ == '__main__':
    arm, seed = sys.argv[1],int(sys.argv[2])
    folder = ROOT/'runs'/str(seed)/arm
    if not (folder/'episodes.csv').exists():
        data, paths = score(arm,seed)
        if paths:
            np.savetxt(folder/'paths.csv', np.asarray(paths,dtype=object)[:,1:].astype(float),
                       delimiter=',', header='layout,step,x1,y1,x2,y2,x3,y3,l1x,l1y,l2x,l2y,l3x,l3y')
        data.to_csv(folder/'episodes.tmp',index=False)
        (folder/'episodes.tmp').replace(folder/'episodes.csv')
