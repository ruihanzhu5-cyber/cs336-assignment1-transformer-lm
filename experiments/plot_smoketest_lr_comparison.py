from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent
runs = [
    ("LR-low: 1e-4 → 1e-5", "smoketest_lr_low_metrics.csv", "#D97706", "--"),
    ("LR-base: 3e-4 → 3e-5", "smoketest_lr_base_metrics.csv", "#2563A6", "-"),
    ("LR-high: 6e-4 → 6e-5", "smoketest_lr_high_metrics.csv", "#7C3AED", "-"),
]

fig, ax = plt.subplots(figsize=(11, 6.5))
fig.patch.set_facecolor("#FAFAFA")
fig.subplots_adjust(left=.09, right=.98, bottom=.12, top=.82)
fig.suptitle("Smoke-test Learning-rate Ablation", x=.09, y=.96, ha="left", fontsize=19, fontweight="bold")
fig.text(.09, .91, "Only learning rate changed · 20 MB TinyStories · 605,664 parameters · 2,000 steps · warmup 100", color="#555", fontsize=10)

for label, filename, color, style in runs:
    data = np.genfromtxt(root / filename, delimiter=",", names=True)
    ax.plot(data["step"], data["validation_loss"], label=label, color=color, linestyle=style, linewidth=2.3)

ax.set_xlabel("Training step")
ax.set_ylabel("Validation cross-entropy loss (10-batch samples)")
ax.grid(axis="y", color="#DDD", linewidth=.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=3, loc="upper right")
ax.annotate("LR-high sampled val loss: 3.2492", xy=(2000, 3.2492), xytext=(1250, 3.8), arrowprops={"arrowstyle": "->", "color": "#555"}, fontsize=10)

fig.text(.09, .025, "Final 50-batch validation: low 4.5790 (PPL 97.42) · base 3.7264 (PPL 41.53) · high 3.3241 (PPL 27.77)", fontsize=10, color="#444")
output = root / "smoketest_lr_ablation_comparison.png"
fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
print(output)
