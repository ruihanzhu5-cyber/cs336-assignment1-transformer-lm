from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent
first = np.genfromtxt(root / "smoketest_rope_loss.csv", delimiter=",", names=True)
second = np.genfromtxt(root / "smoketest_rope_20mb_loss.csv", delimiter=",", names=True)
steps = np.concatenate([first["step"], second["step"]])
train = np.concatenate([first["train_loss"], second["train_loss"]])
valid = np.concatenate([first["validation_loss"], second["validation_loss"]])
lr = np.concatenate([first["learning_rate"], second["learning_rate"]])

fig, (ax, lr_ax) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
fig.patch.set_facecolor("#FAFAFA")
fig.subplots_adjust(left=.09, right=.98, bottom=.09, top=.83, hspace=.13)
fig.suptitle("Smoke-test RoPE BPE LM: Loss Through 2,000 Steps", x=.09, y=.96, ha="left", fontsize=18, fontweight="bold")
fig.text(.09, .915, "5 MB through step 500; resumed with 20 MB train / 2 MB validation", color="#555", fontsize=10)

ax.plot(steps, train, color="#2563A6", linewidth=1.8, marker="o", markersize=2.7, label="Train loss")
ax.plot(steps, valid, color="#D97706", linewidth=2.2, marker="s", markerfacecolor="white", markersize=2.7, label="Validation loss")
ax.axvline(500, color="#555", linestyle="--", linewidth=1.2)
ax.text(520, 7.45, "Data expanded to 20 MB\nand training resumed", fontsize=9, color="#444")
ax.annotate("Best sampled val loss: 3.7537", xy=(1975, 3.7537), xytext=(1350, 4.45), arrowprops={"arrowstyle":"->", "color":"#555"}, fontsize=10)
ax.set_ylabel("Cross-entropy loss")
ax.grid(axis="y", color="#DDD", linewidth=.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=2)

lr_ax.plot(steps, lr, color="#6B7280", linewidth=2)
lr_ax.fill_between(steps, lr, color="#D1D5DB", alpha=.5)
lr_ax.axvline(500, color="#555", linestyle="--", linewidth=1.2)
lr_ax.set_xlabel("Training step")
lr_ax.set_ylabel("Learning rate")
lr_ax.ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))
lr_ax.grid(axis="y", color="#E1E1E1", linewidth=.8)
lr_ax.spines[["top", "right"]].set_visible(False)

output = root / "smoketest_rope_20mb_loss_curve_2000steps.png"
fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
print(output)
