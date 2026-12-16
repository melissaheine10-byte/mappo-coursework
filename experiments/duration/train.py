"""CPU Simple Spread duration experiment. Run from repository root."""
import argparse
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import torch
from onpolicy.scripts.train.train_mpe import parse_args, get_config, make_train_env
from onpolicy.runner.shared.mpe_runner import MPERunner

ROOT = Path(__file__).resolve().parent
ARMS = ('baseline', 'assignment', 'nearest')
STEPS = (0, 20000, 50000, 100000, 250000, 500000)
SEEDS = range(11, 16)


def config(arm, seed):
    flags = f"""--env_name MPE --scenario_name simple_spread --algorithm_name rmappo
    --experiment_name duration-{arm}-{seed} --seed {seed} --num_agents 3 --num_landmarks 3
    --n_rollout_threads 8 --n_training_threads 1 --episode_length 25 --num_env_steps 500000
    --num_mini_batch 1 --ppo_epoch 10 --use_ReLU --gain 0.01 --lr 7e-4 --critic_lr 7e-4
    --log_interval 1 --cuda --use_wandb"""
    args = parse_args(flags.split(), get_config())
    args.use_recurrent_policy = True
    args.matching_shaping = arm != 'baseline'
    args.potential_mode = arm
    return args


def workers(envs, cmd, states=(None,) * 8):
    for pipe, state in zip(envs.remotes, states, strict=True):
        pipe.send((cmd, state))
    return [pipe.recv() for pipe in envs.remotes]


def train(arm, seed, folder, steps, stop=None):
    folder.mkdir(parents=True, exist_ok=True)
    args = config(arm, seed)
    args.num_env_steps = steps[-1]
    spec = json.dumps(vars(args), sort_keys=True, indent=2)
    path = folder / 'config.json'
    if path.exists() and path.read_text() != spec:
        raise ValueError('Configuration changed')
    path.write_text(spec)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    envs = make_train_env(args)
    runner = MPERunner(dict(all_args=args, envs=envs, eval_envs=None, num_agents=3,
                            device=torch.device('cpu'), run_dir=folder))
    modules = dict(actor=runner.policy.actor, critic=runner.policy.critic,
                   actor_opt=runner.policy.actor_optimizer, critic_opt=runner.policy.critic_optimizer,
                   norm=runner.trainer.value_normalizer)
    buffer = runner.buffer
    start = time.monotonic()
    resume = folder / 'resume.pt'
    history = []
    try:
        if resume.exists():
            # Trusted local state only. Includes worker and NumPy RNG tuples.
            state = torch.load(resume, map_location='cpu')
            for name, module in modules.items():
                module.load_state_dict(state[name])
            workers(envs, 'spread_restore', state['workers'])
            for name, value in state['boundary'].items():
                getattr(buffer, name)[0] = value
            np.random.set_state(state['numpy'])
            torch.set_rng_state(state['torch'])
            history = state['history']
        else:
            runner.warmup()
        first = len(history) * 200
        print(platform.platform(), torch.__version__, arm, seed, 'restart step', first)
        for n in range(first, (stop or steps[-1]) + 1, 200):
            if n > first:
                for t in range(25):
                    values, actions, logs, hidden, critic, moves = runner.collect(t)
                    runner.insert((*envs.step(moves), values, actions, logs, hidden, critic))
                runner.compute()
                info = runner.train()
                score = float(buffer.rewards.mean() * 25)
                if not np.isfinite([score, *map(float, info.values())]).all():
                    raise ArithmeticError(n)
                history.append([n, score, float(info['value_loss'])])
            if n in steps:
                tmp = folder / 'model.tmp'
                torch.save({key: modules[key].state_dict() for key in ('actor','critic')}, tmp)
                tmp.replace(folder / f'{n}.pt')
            if n in steps or n % 10000 == 0:
                # At update boundaries workers have already reset. Velocities and
                # communication are zero. Only positions are random at reset.
                fields = ('obs','share_obs','masks','rnn_states','rnn_states_critic')
                payload = {k: v.state_dict() for k, v in modules.items()}
                payload.update(workers=workers(envs,'spread_snapshot'), numpy=np.random.get_state(),
                               torch=torch.get_rng_state(), history=history,
                               boundary={k:getattr(buffer,k)[0].copy() for k in fields})
                torch.save(payload, folder / 'resume.tmp')
                (folder / 'resume.tmp').replace(resume)
                (folder / 'updates.json').write_text(json.dumps(history))
                print(n, 'steps', round(time.monotonic()-start,2), 'seconds since launch',
                      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'KiB parent RSS')
    finally:
        envs.close()
        runner.writter.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('seed', type=int, choices=SEEDS)
    opts = parser.parse_args()
    train(opts.arm, opts.seed, ROOT/'runs'/str(opts.seed)/opts.arm, STEPS)
