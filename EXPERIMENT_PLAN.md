# Does matching-distance shaping improve early coordination in Simple Spread?

The baseline replay found a landmark within reach on 201 of 2,400 post-action steps (8.38%). Final one-to-one coverage averaged 0.104 of three landmarks. Use a continuous distance signal so training feedback is available outside the occupancy radius. This diagnostic motivates a test; it does not establish that shaping improves learning.

Compare the archived recurrent MAPPO baseline with the same algorithm trained using a shared potential-based shaping term. Define the potential as minus the minimum summed distance over all six one-to-one assignments. Use a fixed coefficient of 1.0 in environment reward units and the runner's discount in the difference between discounted next potential and current potential. Set terminal potential to zero at step 25. Add the term once to the shared team reward. Before training, test permutation invariance, unique matching on an ambiguous layout, team reward aggregation and the discounted telescoping identity through the terminal step.

Match the existing three training seeds (1–3), 20,000 steps per seed, eight rollout environments and PPO settings. Use deterministic evaluation on 64 fresh layouts (91001–91064) for both conditions. Primary outcome is mean final maximum one-to-one coverage at distance strictly below 0.1. Report paired differences for each training seed. Secondary outcomes are final matching distance, original team return and distinct pair collisions per episode. Positive mean paired coverage difference supports the directional prediction at this budget; report seed disagreement and sparse counts explicitly. Keep evaluation rewards original and record all results.

## Compute and seed-count decision, 10 December 2026

Before any shaped training, extend the primary comparison from three to five matched seed pairs (1–5). This supersedes the seed count above. Keep all other protocol choices fixed, including zero tuning runs for either condition. The three archived controls reached 20,000 steps at 337, 441 and 366 environment steps/s. Dividing 20,000 by each rate gives roughly 45–59 seconds of runner time per seed. Five pairs require ten checkpoints; reuse three controls and train two controls plus five shaped policies. At baseline throughput the seven remaining training loops would take roughly 5–7 minutes total. Allow additional time for startup, shaping and evaluation, and record measured wall times separately. Evaluate all ten checkpoints on the same 64 layouts (640 episodes). Fix the five seeds now and show every pair even if effects disagree.

The main comparison still awaits implementation and correctness checks. Keep the original environment, actor inputs, optimizer, batch size and evaluation reward fixed. Report the baseline replay as motivation. Any improvement claim must use the fresh matched comparison, including zero or negative differences.

## Fresh training-seed replication following review
Use previously uninspected training seeds 6–10 for both conditions, at 20,000 steps each. Keep coefficient, optimizer, horizon, batch and primary greedy evaluation unchanged. Use the same 64 layouts to isolate training-seed variation. Report the fresh cohort separately with all five paired differences, mean, sample SD and approximate paired t interval. Layout generalization is conditional on the original test set. This replication was requested after reviewing the original result.

## Duration study — follow-up to the two 20k cohorts

Freeze before main training. Use fresh seeds 11–15 with original, assignment
and nearest-distance rewards for 500,000 steps each, no tuning. Evaluate the
same greedy actors at 0, 20k, 50k, 100k, 250k and 500k on original rewards
and layouts 92001–92256. Preserve the earlier hyperparameters and 25-step
episodes. The simpler potential is minus the sum over landmarks of their
nearest-agent distance. Both shaping arms use weight one and zero terminal
potential. Seed 101 is reserved for implementation and timing checks.

Primary question: does the coverage advantage of assignment shaping grow
from 20k to 500k? For each seed subtract the 20k assignment-minus-control
gap from the 500k gap. Predict a positive change. Report the separate final
gap too: a narrowing deficit need not be an advantage. Use paired seed means,
sample SD and approximate two-sided 95% t intervals (4 df). Layouts are fixed
repeated observations. Report all seeds. Secondary comparisons include
assignment minus nearest, original return, distance, overlaps and normalized
trapezoidal area under the coverage curve. Intermediate points are descriptive.
Show layouts 92001–92003 for seed 11 at 500k regardless of outcome.
Interrupted jobs resume at a saved update boundary. Never drop failed pairs.
