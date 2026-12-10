"""Render the prespecified final coverage comparison from seed-means.csv."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parent
table = pd.read_csv(out / "seed-means.csv").pivot(index="seed", columns="condition", values="coverage")
fig, ax = plt.subplots(figsize=(5.4, 3.5), layout="constrained")
for seed, row in table.iterrows():
    ax.plot([0, 1], [row.baseline, row.shaped], marker="o", label=f"Seed {seed}")
ax.set(xticks=[0, 1], xticklabels=["Original reward", "Matching-distance shaping"],
       ylabel="Mean final landmarks covered (out of 3)", xlim=(-0.2, 1.2))
ax.set_ylim(bottom=0)
ax.grid(axis="y", alpha=0.2)
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
fig.savefig(out / "paired-coverage.pdf")
