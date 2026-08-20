"""Very-high-learning-rate sweep to expose instability."""

import tune_vocab10k_sweep as sweep


sweep.LEARNING_RATES = (3.2e-2, 6.4e-2, 1.28e-1, 2.56e-1)
sweep.OUT_CSV = sweep.BASE / "experiments/tune_vocab10k_veryhighlr.csv"
sweep.OUT_PLOT = sweep.BASE / "experiments/tune_vocab10k_veryhighlr_loss.png"


if __name__ == "__main__":
    sweep.main()
