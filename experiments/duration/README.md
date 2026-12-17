# Does additional training change the effect of assignment shaping?

Use the [fixed protocol](../../EXPERIMENT_PLAN.md) and [training history](../../WORK_LOG.md).
Earlier studies saw low endpoint coverage after 20k steps. The main contrast
here measures whether the assignment-minus-original gap changes over another
480k interactions. Improvement in both arms alone cannot answer that question.

## Reproduction on Linux CPU

From the repository root, use the pinned environment. The first two commands
create it outside the checkout. The last command rebuilds all summaries and
figures from completed episode files. It rejects incomplete panels.

```bash
uv venv --python 3.10.22 ../duration-env
uv pip install --python ../duration-env/bin/python -r requirements-coursework.txt --torch-backend cpu
source ../duration-env/bin/activate
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python experiments/duration/report.py
```

## Repeat training

Use a separate fresh clone and the activated environment above. Run the following once from its root. The first command preserves the supplied runs inside this copy. The check uses development seed 101. The launcher trains seeds 11–15 under three rewards and evaluates six checkpoints per run.

```bash
mv -T experiments/duration/runs experiments/duration/archived-runs &&
python experiments/duration/check.py &&
bash experiments/duration/run.sh
```

If interrupted during training, rerun only `bash experiments/duration/run.sh`. The original 15 training processes took about three hours in total on a two-core CPU allocation, plus evaluation. New runs can vary across machines.

The launcher takes an exclusive lock.
Local resume files save optimizer, critic normalization, recurrent masks,
generator states and reset positions at least every 10k steps. Use only trusted
local resumes. Portable numbered files contain actor and critic weights alone.
A new machine without resume state can retrain individual missing runs from zero.
Allow several hours on two CPU cores, plus evaluation. The pilot uses seed 101.

Each runs/SEED/ARM folder contains configuration, numbered models, timing log,
update history (step, training score including shaping, value loss) and original
reward episodes. For a fresh evaluation move the existing episodes.csv aside
and run e.g. `python experiments/duration/evaluate_duration.py baseline 11`.
The original study's run1 folders are never read.

## Reading the outputs

The analysis directory contains seed means, paired contrasts and four figures
in PDF and PNG. Learning and effects show means and pointwise approximate 95%
t intervals across five seeds. The horizontal axis is linear to 20k and then
logarithmic. Final connects the three conditions within seed. Trajectories
show seed 11 on layouts 92001–92003. Circles outline landmark radii, filled dots
show positions after the first action and crosses show final positions.
Mean coverage over training integrates the plotted checkpoints on the original
linear step scale and divides by 500,000. Intervals condition on the same 256
layouts. Treat secondary comparisons as descriptive.
