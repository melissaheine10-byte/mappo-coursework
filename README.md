# Simple Spread | Training duration study

[Study instructions and figures](experiments/duration/) |
[Protocol](EXPERIMENT_PLAN.md) | [Run history](WORK_LOG.md) |
[Original comparison](experiments/spread-shaping/) |
[Replication](experiments/spread-review/)

Does the effect of assignment-distance shaping on coordination change between
20,000 and 500,000 training steps? This branch compares three rewards on five
fresh matched seeds. The 20k studies below are separate preliminary evidence.

## Reproduce the duration study

On Linux with Bash, Git and [uv](https://docs.astral.sh/uv/getting-started/installation/), run these commands from a fresh directory. A CPU is sufficient. If already at the root of the study branch, skip the first two lines.

```bash
git clone --branch experiments/training-duration --single-branch https://github.com/melissaheine10-byte/mappo-coursework.git mappo-duration
cd mappo-duration
uv venv --python 3.10.22 ../duration-env
uv pip install --python ../duration-env/bin/python -r requirements-coursework.txt --torch-backend cpu
source ../duration-env/bin/activate
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python experiments/duration/report.py
```

This rebuilds four figures and the summary tables from 23,040 saved evaluation episodes without training. In `experiments/duration/analysis/contrasts.csv`, look for `assignment minus baseline change`. The expected mean is **0.00390625 landmarks** (approximate 95% interval −0.0530 to 0.0608). This measures how the assignment advantage changed from 20k to 500k steps.

[Repeat training or evaluate saved checkpoints](experiments/duration/README.md#repeat-training) · [View plots and CSVs](experiments/duration/analysis/)

The setup check and upstream installation notes below are historical background. The commands above cover the duration study.

OpenAI Codex (OpenAI, https://openai.com/codex/) assisted with literature
screening, debugging, study design, implementation, training, evaluation and
documentation. The paper is kept private during marking.

# MAPPO

## Duration results

The assignment-minus-baseline coverage gap increased by 0.0039 landmarks
between 20k and 500k (approximate paired 95% interval -0.0530 to 0.0608).
The data give little evidence of a growing assignment advantage.
[Paired contrasts](experiments/duration/analysis/contrasts.csv) |
[All figures and tables](experiments/duration/analysis/)

![Mean performance across the five training seeds](experiments/duration/analysis/learning.png)

## Coursework setup check

This coursework starts from [the authors’ MAPPO repository](https://github.com/marlbenchmark/on-policy) at commit [`de66d7a4b23fac2513f56f96f73b3f5cb96695ac`](https://github.com/marlbenchmark/on-policy/commit/de66d7a4b23fac2513f56f96f73b3f5cb96695ac). The upstream code is provided under the [MIT licence](LICENSE).

Source paper — Chao Yu, Akash Velu, Eugene Vinitsky, Jiaxuan Gao, Yu Wang, Alexandre Bayen, and Yi Wu. [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://papers.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html). NeurIPS 2022, Datasets and Benchmarks Track.

### Environment

Run the following from the repository root. The tested environment used Python 3.10.22 on macOS 14.5 (`x86_64`) with CPU execution. The [coursework dependency list](requirements-coursework.txt) records the installed package versions. The upstream `absl-py==0.9.0` fails to build on Python 3.10, so this environment uses `absl-py==2.1.0`.

```bash
conda create --yes --override-channels -c conda-forge \
  --prefix ../.mappo-conda-envs/mappo-coursework python=3.10.22 pip
../.mappo-conda-envs/mappo-coursework/bin/python -m pip install -r requirements-coursework.txt
../.mappo-conda-envs/mappo-coursework/bin/python -m pip install -e .
../.mappo-conda-envs/mappo-coursework/bin/python -m pip check
```

### Simple Spread

The command uses the authors’ training entry point with three agents, three landmarks, and seed 1. In the upstream argument parser, `--cuda` selects CPU and `--use_wandb` selects local TensorBoard logging.

```bash
set -o pipefail
/usr/bin/time -p ../.mappo-conda-envs/mappo-coursework/bin/python -u onpolicy/scripts/train/train_mpe.py \
  --env_name MPE --scenario_name simple_spread \
  --algorithm_name rmappo --experiment_name spread-smoke \
  --num_agents 3 --num_landmarks 3 --seed 1 \
  --n_rollout_threads 1 --n_training_threads 1 \
  --episode_length 25 --num_env_steps 25 \
  --num_mini_batch 1 --ppo_epoch 10 --use_ReLU \
  --gain 0.01 --lr 7e-4 --critic_lr 7e-4 \
  --log_interval 1 --cuda --use_wandb \
  2>&1 | tee spread-smoke.log
```

The 19 November 2026 setup check exited successfully after 25 of 25 environment steps and one rollout-and-update cycle. The runner logged `average episode rewards is -159.88256931304932`. End-to-end wall time was 89.61 seconds, including Matplotlib’s first-run font-cache build. The raw console log is `spread-smoke.log`. Local TensorBoard logs and `actor.pt` and `critic.pt` are under `onpolicy/scripts/results/MPE/simple_spread/rmappo/spread-smoke/run1/`. Later launches use incremented run directories.

The first run establishes that training and checkpointing work. The Figure 1 reproduction requires a longer experiment with repeated seeds.

## New Update！！！We support SMAC V2 now～

Chao Yu*, Akash Velu*, Eugene Vinitsky, Jiaxuan Gao, Yu Wang, Alexandre Bayen, and Yi Wu. 

This repository implements MAPPO, a multi-agent variant of PPO. The implementation in this repositorory is used in the paper "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games" (https://arxiv.org/abs/2103.01955). This repository is heavily based on https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail. We also make the off-policy repo public, please feel free to try that. [off-policy link](https://github.com/marlbenchmark/off-policy)

<font color="red"> All hyperparameters and training curves are reported in appendix, we would strongly suggest to double check the important factors before runing the code, such as the rollout threads, episode length, ppo epoch, mini-batches, clip term and so on. <font color='red'>Besides, we have updated the newest results on google football testbed and suggestions about the episode length and parameter-sharing in appendix, welcome to check that. </font>

<font color="red"> We have recently noticed that a lot of papers do not reproduce the mappo results correctly, probably due to the rough hyper-parameters description. We have updated training scripts for each map or scenario in /train/train_xxx_scripts/*.sh. Feel free to try that.</font>


## Environments supported:

- [StarCraftII (SMAC)](https://github.com/oxwhirl/smac)
- [Hanabi](https://github.com/deepmind/hanabi-learning-environment)
- [Multiagent Particle-World Environments (MPEs)](https://github.com/openai/multiagent-particle-envs)
- [Google Research Football (GRF)](https://github.com/google-research/football)
- [StarCraftII (SMAC) v2](https://github.com/oxwhirl/smacv2)

## 1. Usage
**WARNING: by default all experiments assume a shared policy by all agents i.e. there is one neural network shared by all agents**

All core code is located within the onpolicy folder. The algorithms/ subfolder contains algorithm-specific code
for MAPPO. 

* The envs/ subfolder contains environment wrapper implementations for the MPEs, SMAC, and Hanabi. 

* Code to perform training rollouts and policy updates are contained within the runner/ folder - there is a runner for 
each environment. 

* Executable scripts for training with default hyperparameters can be found in the scripts/ folder. The files are named
in the following manner: train_algo_environment.sh. Within each file, the map name (in the case of SMAC and the MPEs) can be altered. 
* Python training scripts for each environment can be found in the scripts/train/ folder. 

* The config.py file contains relevant hyperparameter and env settings. Most hyperparameters are defaulted to the ones
used in the paper; however, please refer to the appendix for a full list of hyperparameters used. 


## 2. Installation

 Here we give an example installation on CUDA == 10.1. For non-GPU & other CUDA version installation, please refer to the [PyTorch website](https://pytorch.org/get-started/locally/). We remark that this repo. does not depend on a specific CUDA version, feel free to use any CUDA version suitable on your own computer.

``` Bash
# create conda environment
conda create -n marl python==3.6.1
conda activate marl
pip install torch==1.5.1+cu101 torchvision==0.6.1+cu101 -f https://download.pytorch.org/whl/torch_stable.html
```

```
# install on-policy package
cd on-policy
pip install -e .
```

Even though we provide requirement.txt, it may have redundancy. We recommend that the user try to install other required packages by running the code and finding which required package hasn't installed yet.

### 2.1 StarCraftII [4.10](http://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip)

   

``` Bash
unzip SC2.4.10.zip
# password is iagreetotheeula
echo "export SC2PATH=~/StarCraftII/" >> ~/.bashrc
```

* download SMAC Maps, and move it to `~/StarCraftII/Maps/`.

* To use a stableid, copy `stableid.json` from https://github.com/Blizzard/s2client-proto.git to `~/StarCraftII/`.

For SMAC v2, please refer to https://github.com/oxwhirl/smacv2.git. Make sure you have the `32x32_flat.SC2Map` map file in your `SMAC_Maps` folder.

### 2.2 Hanabi
Environment code for Hanabi is developed from the open-source environment code, but has been slightly modified to fit the algorithms used here.  
To install, execute the following:
``` Bash
pip install cffi
cd envs/hanabi
mkdir build & cd build
cmake ..
make -j
```
Here are all hanabi [models](https://drive.google.com/drive/folders/1RIcP_rG9NY9UzaWfFsIncDcjASk5h4Nx?usp=sharing).

### 2.3 MPE

``` Bash
# install this package first
pip install seaborn
```

There are 3 Cooperative scenarios in MPE:

* simple_spread
* simple_speaker_listener, which is 'Comm' scenario in paper
* simple_reference

### 2.4 GRF

Please see the [football](https://github.com/google-research/football/blob/master/README.md) repository to install the football environment.

## 3.Train
Here we use train_mpe.sh as an example:
```
cd onpolicy/scripts
chmod +x ./train_mpe.sh
./train_mpe.sh
```
Local results are stored in subfold scripts/results. Note that we use Weights & Bias as the default visualization platform; to use Weights & Bias, please register and login to the platform first. More instructions for using Weights&Bias can be found in the official [documentation](https://docs.wandb.ai/). Adding the `--use_wandb` in command line or in the .sh file will use Tensorboard instead of Weights & Biases. 

We additionally provide `./eval_hanabi_forward.sh` for evaluating the hanabi score over 100k trials. 

## 4. Publication

If you find this repository useful, please cite our [paper](https://arxiv.org/abs/2103.01955):
```
@inproceedings{
yu2022the,
title={The Surprising Effectiveness of {PPO} in Cooperative Multi-Agent Games},
author={Chao Yu and Akash Velu and Eugene Vinitsky and Jiaxuan Gao and Yu Wang and Alexandre Bayen and Yi Wu},
booktitle={Thirty-sixth Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
year={2022}
}
```


## Coursework results and reproduction

In the pinned Python environment described above, run from the repository root. The ten archived final checkpoints allow the primary table and figure to be regenerated directly.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
python experiments/spread-shaping/compare.py
python experiments/spread-shaping/plot.py
python experiments/spread-shaping/random_reference.py
```

The outputs under `experiments/spread-shaping/` include per-episode records, seed means, paired differences, paired-coverage.pdf and uniform-random.csv. The latter uses five independent action draws per layout across 64 layouts; each agent samples uniformly among its five actions at every step. The training scripts and logs record the exact flags and per-run timings. See [scientific interpretation](COURSEWORK_GUIDE.md) and [the matched protocol](EXPERIMENT_PLAN.md).

For the fresh CPU installation audit, use Python 3.10.22 and run:
```bash
uv venv --python 3.10.22 ../spread-venv
uv pip install --python ../spread-venv/bin/python -r requirements-coursework.txt --torch-backend cpu
PYTHONPATH=. ../spread-venv/bin/python experiments/spread-shaping/compare.py
PYTHONPATH=. ../spread-venv/bin/python experiments/spread-review/replay.py
```
The review replay records both decoding modes for each step.
