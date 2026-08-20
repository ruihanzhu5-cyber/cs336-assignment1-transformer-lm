from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).parent
data = np.genfromtxt(root / "smoketest_rope_loss.csv", delimiter=",", names=True)

plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold"})
fig, (ax, lr_ax) = plt.subplots(
    2,
    1,
    figsize=(10, 7),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 1]},
    constrained_layout=False,
)
fig.patch.set_facecolor("#FAFAFA")
fig.subplots_adjust(left=0.09, right=0.98, bottom=0.09, top=0.84, hspace=0.12)

ax.plot(data["step"], data["train_loss"], color="#2563A6", marker="o", markersize=4, linewidth=2, label="Train loss")
ax.plot(data["step"], data["validation_loss"], color="#D97706", marker="s", markerfacecolor="white", markersize=4, linewidth=2, label="Validation loss")
fig.suptitle("Smoke-test RoPE BPE LM: Loss During Training", x=0.09, y=0.965, ha="left", fontsize=18, fontweight="bold")
fig.text(0.09, 0.925, "TinyStories 5 MB train / 1 MB validation · 605,664 parameters · 500 steps", color="#555555", fontsize=10)
ax.set_ylabel("Cross-entropy loss")
ax.grid(axis="y", color="#D8D8D8", linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=2)
ax.annotate("Final validation loss: 4.8327", xy=(500, 4.8327), xytext=(330, 5.45), arrowprops={"arrowstyle": "->", "color": "#555555"}, color="#333333")

lr_ax.plot(data["step"], data["learning_rate"], color="#6B7280", linewidth=2)
lr_ax.fill_between(data["step"], data["learning_rate"], color="#D1D5DB", alpha=0.45)
lr_ax.set_xlabel("Training step")
lr_ax.set_ylabel("Learning rate")
lr_ax.ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))
lr_ax.grid(axis="y", color="#E1E1E1", linewidth=0.8)
lr_ax.spines[["top", "right"]].set_visible(False)

output = root / "smoketest_rope_loss_curve.png"
fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
print(output)
