# From-Scratch Transformer Language Model

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformer-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-experimental-2ea44f)

This repository contains my implementation and experimental extension of the
Stanford CS336 Assignment 1 codebase. I implemented the core components of a
GPT-style decoder-only language model from first principles, trained it on
TinyStories, and ran controlled experiments on tokenization, model capacity,
data scale, learning rate, and training length.

The goal was not to reproduce ChatGPT, but to understand a language model
end to end: text becomes BPE tokens, tokens are processed by causal
self-attention blocks, and the model learns next-token prediction.

## Highlights

- Implemented a byte-level BPE tokenizer with special-token handling.
- Implemented RMSNorm, SwiGLU, causal multi-head self-attention, RoPE, and a
  decoder-only Transformer language model in PyTorch.
- Implemented AdamW training, gradient clipping, warmup, cosine learning-rate
  decay, checkpoint save/load, evaluation, and top-k sampling.
- Built reproducible smoke-test pipelines and logged metrics for controlled
  comparisons.

## Best experimental result

| Configuration | Value |
| --- | ---: |
| Dataset | TinyStories, 100 MB train / 10 MB validation |
| Tokenizer | BPE, vocabulary size 5,000 |
| Model | 6 Transformer layers, 1,624,800 parameters |
| Training | 5,000 steps, cosine decay, max LR `6e-4` |
| Final validation loss | `2.7640` |
| Final perplexity | `15.86` |

The model generated multi-sentence TinyStories-style continuations with
recognizable characters, locations, and short narrative structure. These are
small-scale educational experiments, not claims of production-quality text
generation.

## What I learned

1. **Tokenization changes the learning problem.** BPE produces a more
   efficient sequence than byte-level modeling and makes generated text easier
   to interpret.
2. **Optimization is a first-class design choice.** Warmup and cosine decay
   stabilized training, while the learning-rate sweep showed that too small a
   rate under-trained the model and too large a rate caused instability.
3. **Capacity and data interact.** Increasing depth from 2 to 4 to 6 layers
   improved the validation curve, while more data and training steps improved
   longer generations.
4. **Evaluation needs more than one number.** I tracked train loss,
   validation loss, perplexity, learning-rate schedules, checkpoints, and
   qualitative samples together.

## Selected experiments

### Learning-rate ablation

![Learning-rate ablation](experiments/smoketest_lr_ablation_comparison.png)

With the same tokenizer, data, model, seed, and 2,000-step budget, the
`6e-4 -> 6e-5` schedule reached validation perplexity `27.77`, compared with
`41.53` for the baseline `3e-4 -> 3e-5` schedule and `97.42` for the low-rate
run.

### Training curves and tuning

![Training loss curve](experiments/smoketest_rope_20mb_loss_curve_2000steps.png)

Additional vocabulary and learning-rate sweeps are shown in
[`artifacts/tuning/`](artifacts/tuning/). The complete experiment log and
per-step metrics are available in
[`experiments/SMOKETEST_RESULTS.md`](experiments/SMOKETEST_RESULTS.md) and the
[`experiments/`](experiments/) directory. Large raw datasets and checkpoints
are intentionally excluded from this public repository.

## Repository layout

```text
cs336_basics/   tokenizer, Transformer modules, and training/evaluation scripts
experiments/    experiment drivers, metrics, plots, and result summaries
artifacts/      compact tokenizer and tuning artifacts
tests/          assignment tests and adapters
```

## Reproduction

```bash
uv sync
uv run pytest
uv run python cs336_basics/train_bpe_lm_smoketest.py --help
```

This repository is an educational implementation based on the Stanford CS336
course materials. Please respect the course's academic-integrity and
redistribution policies.
