# Smoke-test experiment log

All experiments in this file are development smoke tests, not formal assignment results.

## smoketest_cpu_50steps

- Model: 2 layers, d_model 64, 4 heads, d_ff 172, byte vocabulary 256
- Data: first 1 MB of TinyStories train
- Context length: 64; batch size: 4; AdamW learning rate: 3e-4
- Result: loss 5.7263 -> 4.4284 over 50 steps

## smoketest_cpu_100steps

- Same model and data configuration as above
- Result: loss 5.7263 -> 3.2698 over 100 steps
- Validation: loss 3.2339, perplexity 25.38 over 100 batches
- Note: generated output was not coherent; byte sampling produced invalid UTF-8 bytes

## smoketest_bpe_5mb_vocab2000

- Data: TinyStories 5 MB fixture
- Vocabulary size: 2,000; merges: 1,743; special token: `<|endoftext|>`
- Training time: 1.469 seconds on CPU
- Validation phrase: 12 BPE tokens; encode/decode round-trip passed

## smoketest_bpe_lm_300steps

- BPE tokenizer: 2,000 vocabulary, trained on the 5 MB TinyStories fixture
- LM data: 5 MB train (1,361,690 tokens), 1 MB validation (271,605 tokens)
- Model: 617,952 parameters; 2 layers; d_model 96; 4 heads; d_ff 256
- Context length: 128; batch size: 8; AdamW learning rate: 3e-4
- Result: train loss 7.7426 -> 4.9796 over 300 steps
- Final validation loss: 5.1283; perplexity: 168.73
- Generated text contains recognizable English/story patterns but is not yet coherent

## smoketest_rope_bpe_lm_500steps

- Architecture upgraded to RoPE; learned absolute position embeddings removed
- BPE/data/model dimensions are otherwise comparable to the 300-step smoke test
- Added linear warmup, cosine learning-rate decay, top-k 50 generation, periodic checkpoints, and resume support
- Model: 605,664 parameters
- Result: train loss 7.8384 -> 4.6725 over 500 steps
- Final validation loss: 4.8327; perplexity: 125.54
- Checkpoints saved at steps 250 and 500
- Generated text contains recognizable names, sentence fragments, dialogue, and TinyStories patterns, but is not coherent yet

## smoketest_rope_bpe_lm_20mb_step2000

- Resumed from `smoketest_rope_bpe_lm_step500.pt`
- LM data expanded to 20 MB train (5,444,627 tokens) and 2 MB validation (543,499 tokens)
- Added 1,500 steps, ending at global step 2,000
- Same RoPE model: 605,664 parameters; context 128; batch size 8
- Final train loss: 3.7399
- Final validation loss: 3.8023; perplexity: 44.80
- Best sampled validation result during the run: loss 3.7537; perplexity 42.68 at step 1,975
- Generated output formed a recognizable short story structure and emitted `<|endoftext|>`

## smoketest_lr_base_clean_2000steps

- Clean control baseline trained from scratch on 20 MB train / 2 MB validation
- Fixed global schedule: total 2,000 steps; 100-step linear warmup; cosine decay from 3e-4 to 3e-5
- Schedule metadata is stored in checkpoints and must match when resuming, preventing learning-rate resets
- Same seed, tokenizer, 605,664-parameter RoPE model, context 128, and batch size 8
- Final train loss: 3.7022
- Final 50-batch validation loss: 3.7264; perplexity: 41.53
- Best 10-batch sampled validation loss: 3.6199 at step 1,950
- Training-loop elapsed time: 47.7 seconds (excludes process startup and BPE encoding)

## smoketest_learning_rate_ablation

- Controlled 2,000-step runs; only max/min learning rate changed
- LR-low (1e-4 -> 1e-5): validation loss 4.5790; perplexity 97.42
- LR-base (3e-4 -> 3e-5): validation loss 3.7264; perplexity 41.53
- LR-high (6e-4 -> 6e-5): validation loss 3.3241; perplexity 27.77
- LR-high converged fastest and did not diverge; it is the best of the three tested schedules

## smoketest_model_4layer

- Controlled model-capacity test: increased Transformer layers from 2 to 4
- Kept LR-high schedule (`6e-4 -> 6e-5`), data, tokenizer, batch, context, seed, and 2,000 steps fixed
- Parameters: 827,232 (vs. 605,664 for the 2-layer model)
- Final train loss: 3.1268
- Final 50-batch validation loss: 3.1853; perplexity: 24.17
- Last logged 10-batch validation loss: 3.1458; perplexity: 23.24
- Generated text was more coherent, with a named character, emotion, event, and short story arc

## smoketest_data40mb_4layer

- Controlled data-size test: 40 MB train / 4 MB validation, compared with 20 MB / 2 MB
- Same 4-layer, 827,232-parameter RoPE model and LR-high schedule (`6e-4 -> 6e-5`)
- Train tokens: 10,888,558; validation tokens: 1,086,298
- Final train loss: 3.0905
- Final 50-batch validation loss: 3.2068; perplexity: 24.70
- The 40 MB run improved the logged validation curve substantially in the early/middle phase, while the final 2,000-step PPL was similar to the 20 MB run; longer training may be needed to realize the full data benefit

## smoketest_data40mb_4layer_3000steps

- Same 40 MB train / 4 MB validation data and 4-layer model as the previous run
- Total steps increased from 2,000 to 3,000; warmup increased to 150 steps to preserve the 5% warmup ratio
- Final train loss: 2.9347
- Final 50-batch validation loss: 2.9664; perplexity: 19.42
- Best sampled validation loss: 2.9125 at step 2,875; perplexity 18.40
- Generated text was more coherent and maintained a named character and short narrative for longer

## smoketest_expA_40mb_4layer_5000steps

- Baseline extension: same 40 MB train / 4 MB validation data and 4-layer model
- Total steps increased to 5,000; warmup 250 steps; LR-high schedule `6e-4 -> 6e-5`
- Final train loss: 2.6206
- Final 50-batch validation loss: 2.7847; perplexity: 16.20
- Generated text sustained a multi-sentence story longer than the 3,000-step run
- Experiment B (40 MB retrained BPE) and C (100 MB + larger model) remain pending

## smoketest_expB_40mb_vocab5000_4layer_5000steps

- Retrained BPE on 40 MB: vocabulary 5,000, 4,743 merges
- 4-layer model; 1,403,232 parameters; 40 MB train / 4 MB validation
- Final train loss: 3.0285
- Final 50-batch validation loss: 2.8126; perplexity: 16.65
- Generated text had stronger multi-sentence character and event structure than the 2,000-vocabulary baseline

## smoketest_expC_100mb_vocab5000_6layer_5000steps

- Retrained BPE on 100 MB: vocabulary 5,000, 4,743 merges
- 6-layer model; 1,624,800 parameters; 100 MB train / 10 MB validation
- Final train loss: 2.7406
- Final 50-batch validation loss: 2.7640; perplexity: 15.86
- Generated text sustained a named character, friend, location, and multi-sentence scene
