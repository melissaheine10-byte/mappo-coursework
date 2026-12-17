# Coursework work log

## 2026-11-19 — Simple Spread setup check

The coursework README reports a CPU run on macOS 14.5 (x86_64) with Python 3.10.22 and the versions in `requirements-coursework.txt`. The README’s `spread-smoke` command ran recurrent MAPPO with three agents, three landmarks, and seed 1. It completed 25/25 environment steps and one rollout-and-update cycle, with average episode reward `-159.88256931304932`. Wall time was 89.61 s, including the first Matplotlib font-cache build. The README identifies `spread-smoke.log` as the console log and `onpolicy/scripts/results/MPE/simple_spread/rmappo/spread-smoke/run1/` as the location of local TensorBoard logs and actor and critic checkpoints.

## 2026-12-09 — Simple Spread CPU repeat

Ran from `/workspace/mappo-coursework` on branch `coursework`, commit `d08b081fd7f8f1f3de55d6716dff2e730b99276f`. The host was Debian GNU/Linux 13 (x86_64). An initial shell script inherited CRLF line endings from the README, causing an invalid `pipefail` option and command-not-found errors for the option lines. After converting to LF, the command with the default Python 3.12.14 stopped at line 4 of the entry point with `ModuleNotFoundError: No module named 'wandb'`.

Created a Python 3.10.22 virtual environment and installed the coursework pins with the CPU build of PyTorch (2.2.2+cpu).

```bash
UV_CACHE_DIR=/workspace/work/cache UV_PYTHON_INSTALL_DIR=/workspace/work/python uv venv --python 3.10 ../work/venv
UV_CACHE_DIR=/workspace/work/cache uv pip install --python ../work/venv/bin/python -r requirements-coursework.txt --torch-backend cpu
```

Exact training command, using Bash's built-in timer and the checkout on the Python import path:

```bash
set -o pipefail
{ time -p env MPLCONFIGDIR=/workspace/work/matplotlib PYTHONPATH=. ../work/venv/bin/python -u onpolicy/scripts/train/train_mpe.py \
  --env_name MPE --scenario_name simple_spread \
  --algorithm_name rmappo --experiment_name spread-smoke \
  --num_agents 3 --num_landmarks 3 --seed 1 \
  --n_rollout_threads 1 --n_training_threads 1 \
  --episode_length 25 --num_env_steps 25 \
  --num_mini_batch 1 --ppo_epoch 10 --use_ReLU \
  --gain 0.01 --lr 7e-4 --critic_lr 7e-4 \
  --log_interval 1 --cuda --use_wandb
} 2>&1 | tee ../work/spread-smoke.log
```

Exit status 0. The runner selected CPU, completed one rollout and PPO update at 25/25 steps, and reported average episode reward `-159.88256931304932`, matching November. Wall time was 15.53 s. Fontconfig repeatedly printed `Fontconfig error: No writable cache directories` during startup. The console log is `../work/spread-smoke.log`.

Verified TensorBoard event files, `logs/summary.json`, and nonempty `models/actor.pt` and `models/critic.pt` under `onpolicy/scripts/results/MPE/simple_spread/rmappo/spread-smoke/run1/`. This exercises environment stepping, the recurrent policy and critic update, local metric logging, and checkpoint writing. The session ended at the requested 25 steps.

## 2026-12-09 — Interpreting the Simple Spread baseline

Reviewed the archived coursework brief, the upstream spread launcher, scenario reward, environment wrapper and runner. The launcher requests 20 million environment steps and 128 rollout workers (3,200 transitions per update). The setup check used 25 transitions per update. Both the total budget and the update batch size matter when designing a scaled reproduction.

Tested a hand-constructed state using the same Debian CPU environment and Python 3.10.22: `MPLCONFIGDIR=/workspace/work/matplotlib PYTHONPATH=. ../work/venv/bin/python ../work/reward_check.py`. Placed each agent exactly on its own landmark at x = 0, 0.5, 1 and y = 0. All three scenario rewards were -1 because the collision loop includes the agent itself. The wrapper sums these rewards, so the best possible team step reward is -3 and the upper bound on the 25-step training return is -75. The first diagnostic attempt omitted episode_length and raised AttributeError; passing 25 fixed it. Used a writable Matplotlib cache on retry. No training launched.

Proposed next milestone: align the published Figure 1 Spread reward definition with this runner and design a reduced-budget baseline with several seeds. Keep the upstream reward for comparability. Record final landmark coverage and collisions between distinct agents separately from return. Choose an update batch and total budget before training.

## 2026-12-09 — Reduced-scale recurrent MAPPO baseline

**Question.** How does three-agent Simple Spread performance change over the first 20,000 environment steps? Compare each trained actor with its seeded, untrained initialization on identical held-out initial layouts.

**Published target.** Yu et al. (2022), Figure 1, Spread panel, plots Episode Rewards versus Timesteps through 20 million steps; section 4.2 reports ten seeds. The training runner logs mean buffer reward times 25 against cumulative joint environment steps. Each joint step counts once, and each agent receives the summed team reward. This matches the quantities at the axis-label level. The paper does not specify Figure 1's exact action-selection or smoothing procedure there. Use the training curve for comparison and label held-out deterministic evaluation separately. [Paper, Figure 1](https://papers.neurips.cc/paper_files/paper/2022/file/9c1535a02f0ce079433344e14d910597-Paper-Datasets_and_Benchmarks.pdf)

**Budget.** Starting code 2d3c62b; Debian 13 x86_64, Python 3.10.22, torch 2.2.2+cpu, Intel Xeon Platinum 8370C, two CPU cores of quota. Seeds 1, 2 and 3 each receive 100 PPO updates with 8 parallel rollouts × 25 steps (200 transitions/update), 10 PPO epochs and one minibatch. The upstream launcher uses 3,200 transitions/update and 20 million steps. Reducing the worker count fits the CPU quota and changes gradient batch size. We chose 100 updates per seed to measure early learning within an interactive session.

**Commands.** From the repository root, with a fresh experiment name for each training seed (the paths below correspond to the first launch):

```bash
source ../work/venv/bin/activate
export MPLCONFIGDIR=/workspace/work/matplotlib OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
bash experiments/spread-baseline/train.sh > ../work/spread-20k.log 2>&1
for seed in 1 2 3; do
  run="onpolicy/scripts/results/MPE/simple_spread/rmappo/spread-20k-seed-$seed/run1"
  python experiments/spread-baseline/evaluate.py "$seed" "$run/models/actor.pt" > "experiments/spread-baseline/eval-seed-$seed.csv"
done
python experiments/spread-baseline/summarize.py
```

**Evaluation.** For each seed, select the most probable action at each step, once with the seeded initial actor and once with the final checkpoint, on the same 32 layouts (90001–90032). Record team return per episode, the number of landmarks with an agent within distance 0.1 at the final step (out of three), and the total unordered overlapping agent pairs across the 25 steps. Sustained overlap counts once per pair per step. Aggregate episodes within training seed before comparing seeds. Training uses sampled actions and different layouts, so its logged reward can differ from held-out return.

**Outcome.** All three seeds reached 20,000/20,000 steps and produced final checkpoints. Verified 100 training points per seed and 192 evaluation episodes. No training or evaluation errors. First versus last ten-update training mean returns were -202.68 to -185.08 (seed 1), -202.98 to -179.85 (2), and -216.54 to -188.28 (3). Held-out return averaged -297.82 before and -200.28 after training; final seed means were -211.21, -202.64 and -187.00 (sample SD 12.28). Final-step coverage rose from 0.021 to 0.104 of three landmarks; distinct pair overlaps per episode rose from 1.021 to 2.531. Returns improved on all seeds, but endpoint coverage remained low. This supports early learning at the reduced budget; the experiment covers only 0.1% of Figure 1's horizon. Episode-level CSVs, per-update returns and training.png are under experiments/spread-baseline/.

## 2026-12-09 — Archive coursework outputs on GitHub

Prepared the three-seed baseline and December smoke check for repository storage. The console logs and scripts are in `experiments/`. TensorBoard events, scalar summaries and actor/critic checkpoints are in the original run directories under `onpolicy/scripts/results/MPE/simple_spread/rmappo/`. Updated `AGENTS.md` to require committing, pushing and verifying coursework files after each session.

## 2026-12-10 — Checkpoint replay and shaping decision

Ran `PYTHONPATH=. MPLCONFIGDIR=/workspace/work/matplotlib ../work/venv/bin/python experiments/spread-baseline/replay.py` with the existing Python 3.10.22 CPU environment. Replayed the three final actors on layouts 90001–90032. All 96 returns matched the archive within 1e-7, and the archived coverage and collision counts matched exactly. The run exited successfully. Saved all 2,400 post-action measurements in replay.csv.

Seed 1/2/3 had 59/70/72 active steps out of 800 each, where active means at least one agent–landmark distance below 0.1. Across seeds, 45/96 episodes ever activated. Mean final matched landmark counts were 0.125/0.094/0.094. Minimum summed matching distances at the final step averaged 2.178/2.841/1.800. No step achieved full coverage. Proceed to a controlled test of continuous matching-distance shaping as specified in EXPERIMENT_PLAN.md. No training was launched.

## 2026-12-10 — Coursework decisions and write-up guidance

Reviewed the uploaded BIOE70077 version 1.0 brief using pdftotext and checked the decision record against the README, work log, baseline measurements and experiment plan. Added COURSEWORK_GUIDE.md and linked it from AGENTS.md. This documentation session ran no experiments.

## 2026-12-10 — Design readiness review

Compared the screenshot checklist with EXPERIMENT_PLAN.md and the final 20,000-step entries in experiments/spread-baseline/spread-20k.log. Added a run-count and runtime estimate and extended the prospective comparison to five paired seeds before observing shaped results. The main experiment remains pending.

## 2026-12-10 — Five-pair shaping comparison

On the Debian CPU environment documented above (Python 3.10.22, torch 2.2.2+cpu), activated ../work/venv and exported PYTHONPATH=., OPENBLAS_NUM_THREADS=1 and MPLCONFIGDIR=/workspace/work/matplotlib. Ran `python experiments/spread-shaping/check.py`, `bash experiments/spread-shaping/train.sh`, `python experiments/spread-shaping/compare.py` and `python experiments/spread-shaping/plot.py` from the repository root. The assignment, permutation, single shared bonus and terminal telescoping checks passed. All seven new training jobs exited successfully; individual wall times are in their console logs. Verified 100 logged updates ending at 20,000 steps for each of ten checkpoints, including the three archived controls. All 640 deterministic original-reward evaluation episodes completed with finite metrics.

Baseline and shaped mean final one-to-one coverage were 0.084375 and 0.068750 landmarks of three. Paired differences for seeds 1–5 were +0.015625, +0.062500, 0, −0.140625 and −0.015625. Mean difference −0.015625, sample SD 0.075745. Original return fell by 4.431, matching distance increased by 0.284 and pair overlaps fell by 1.419 per episode on average. The directional prediction was unsupported at this fixed budget and coefficient. Raw episode, seed and paired tables and the figure are under experiments/spread-shaping/.

## 2026-12-10 — Uniform reference and reproduction materials

Ran the README random_reference.py command in the pinned CPU environment. All 320 episodes completed. Recorded the implementation, episode data, scientific interpretation and primary table/figure regeneration commands. The additional uniform reference is descriptive and uses separate action RNG streams from the layout generator.

Clean-checkout audit passed at 2fcff1acd5d6fdc17f9c546a18f0716fcbbce547. Cloned the remote branch, reused the existing pinned environment, and ran all three README reproduction commands. All tracked CSVs matched byte-for-byte. Rasterizations of the archived and regenerated PDF at 120 dpi matched byte-for-byte. Packaged this source revision with its settings, results and SUBMISSION_REVISION.txt in supplementary/Simple_Spread_supplementary.zip and checked archive integrity. Use that revision in the private paper’s availability statement. The archive uses a provisional filename pending student identification.

## 2026-12-10 — Reviewer diagnostics
Installed the original pins in a new Python 3.10.22 environment and regenerated the primary outputs in a clean checkout of 2fcff1a. The CSV comparison passed. Ran experiments/spread-review/replay.py to score both decoding modes at all 25 steps. The 1,280 episodes compare the original ten actors on the original 64 layouts. Results are exploratory. No new training is represented by this replay.

Independent replication: ran bash experiments/spread-review/train.sh for both arms at seeds 6–10, reusing the primary training settings. All ten jobs completed. In the newly installed environment, ran experiments/spread-review/compare.py, verifying 100 updates per checkpoint and scoring 640 episodes. Mean original/shaped final coverage was 0.10625/0.07500; paired difference -0.03125 (SD 0.05846). Overlaps increased by 0.172 on average in the new cohort. No coefficient sweep, bootstrapped truncation comparison, epoch sweep or longer training was run.

## Submission documentation review

Reviewed the README and coursework guide with `git grep` in the Linux workspace. Moved the README disclosure out of the public-facing text for separate submission and updated the remote-storage rationale to first person. No training jobs or changes to experimental results.

## Duration follow-up — setup and pilot

Cloud Linux x86_64, two CPU quota, 8 GiB RAM. Installed Python 3.10.22 with
uv and requirements-coursework.txt using --torch-backend cpu (2.2.2+cpu).
Repeated experiments/spread-smoke/check.sh with adjusted paths and experiment
name duration-smoke. A malformed Matplotlib cache path caused a temporary
cache fallback. Reward matched -159.88256931304932. Set writable cache paths
for subsequent work. Ran python experiments/duration/check.py with PYTHONPATH=.
All three seed-101 trials matched uninterrupted weights and update histories
after restart at 1000 of 2000 steps. See experiments/duration/pilot.log.
Started bash experiments/duration/run.sh at protocol revision 12a4ba9.

## Duration completion

All 15 jobs completed continuously despite a monitoring interruption.
Summed training wall time 10,852.873 seconds, excluding evaluation.
No AWS resources used. Each of 90 checkpoints yielded 256 distinct layouts.
Cloned ef5c330 into a new checkout, reused the pinned environment and ran
PYTHONPATH=. python experiments/duration/report.py. Git status was clean,
including all CSV, PNG and PDF outputs. This repeats analysis from saved
episodes, not training. The private report was revised outside Git.

## README verification

Added reproduction commands to both landing pages. On Linux CPU in the existing
pinned environment, ran PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/duration/report.py.
Git showed no changes to analysis files. No retraining was performed.
