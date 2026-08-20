"""High-learning-rate sweep wrapper for the 10K TinyStories experiment."""

import tune_vocab10k_sweep as sweep


sweep.LEARNING_RATES = (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2)
sweep.OUT_CSV = sweep.BASE / "experiments/tune_vocab10k_highlr.csv"
sweep.OUT_PLOT = sweep.BASE / "experiments/tune_vocab10k_highlr_loss.png"


if __name__ == "__main__":
    sweep.main()
