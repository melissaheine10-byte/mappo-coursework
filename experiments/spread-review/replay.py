"""Paired exploratory checkpoint replay on the original held-out layouts."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent / 'spread-baseline'))
from evaluate import MPEEnv, R_Actor, get_config, parse_args
from replay import measure

args = parse_args(['--num_agents','3','--use_ReLU','--gain','0.01'], get_config())
args.use_recurrent_policy = True
torch.set_num_threads(1)
rows = []
with torch.inference_mode():
    for arm in ('spread','shaped'):
        for seed in range(1,6):
            env = MPEEnv(args)
            actor = R_Actor(args,env.observation_space[0],env.action_space[0]).eval()
            path = Path('onpolicy/scripts/results/MPE/simple_spread/rmappo') / f'{arm}-20k-seed-{seed}/run1/models/actor.pt'
            actor.load_state_dict(torch.load(path, weights_only=True))
            for mode in ('greedy','sampled'):
                for layout in range(91001,91065):
                    torch.manual_seed(100000*seed+layout)
                    env.seed(layout)
                    obs = np.asarray(env.reset())
                    h = np.zeros((3,1,64),np.float32)
                    masks = np.ones((3,1),np.float32)
                    for step in range(1,26):
                        a,_,h = actor(obs,h,masks,deterministic=(mode=='greedy'))
                        obs,r,_,_ = env.step(np.eye(5)[a.flatten().numpy()])
                        obs = np.asarray(obs)
                        coverage,distance = measure(env.world)
                        rows.append((arm,seed,mode,layout,step,coverage,distance,r[0][0]))
            env.close()
df=pd.DataFrame(rows,columns='arm seed mode layout step coverage distance reward'.split())
df.to_csv(out/'trajectory.csv.gz',index=False)
end=df[df.step==25].groupby(['mode','seed','arm']).coverage.mean().unstack()
print(end)
print(df.groupby(['mode','arm','seed','layout']).coverage.max().gt(0).groupby(level=[0,1]).mean())
