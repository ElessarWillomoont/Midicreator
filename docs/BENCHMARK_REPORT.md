# GB10 preliminary benchmark report

Measured on 2026-12-03. All values below are actual short-run measurements except the explicitly extrapolated capacity table. Full evidence: `benchmark.json`, `benchmark-batch32.json`, `benchmark-fused.json`, `smoke-evidence.json`, `overfit-evidence.json` and `test-results.txt`.

## Environment and protocol

NVIDIA GB10, ARM64, Python 3.12.3, PyTorch 2.9.1+cu130, CUDA runtime 13.0, driver 580.178.04, Transformers 4.57.3, MidiTok 3.0.6.post1, Symusic 0.6.0. BF16 autocast, FP32 master weights, SDPA, AdamW, clipping 1.0, no torch.compile. Optional FP8/quantization runtimes were absent. This wheel warns about SM12.1 being above its advertised 12.0 maximum; tested kernels nevertheless execute. GPU memory is unified; nvidia-smi cannot report a conventional per-device memory total. JSON records CUDA free/total memory, process RSS, available system memory and PyTorch allocation peaks. Existing inference services were left running, so results are not isolated-machine measurements.

Each benchmark starts from seed 42, draws matching shuffled real training windows from a dedicated generator, uses two unmeasured warmup optimizer steps, and synchronizes CUDA around timing. Baseline/MTP use identical input tokens. Time includes data fetching, transfer, forward/backward, clipping and optimizer update. A 10-step timed context matrix uses batch 8, accumulation 1. The five-step candidate-batch and fused comparisons use batch 32, accumulation 4 (effective batch 128). Nonpadding tokens include boundary tokens; primary-target counts are slightly smaller. Memory peaks include warmup and the runtime/optimizer footprint. Initial/final losses are the last microbatch in the first/final optimizer step, on different data, not heldout test losses or quality evidence.

## Context and architecture matrix

| Model | Context | MTP | Parameters | Tokens/s | Step s | GPU allocated peak GiB | Initial/final t1 loss |
|---|---:|:---:|---:|---:|---:|---:|---:|
| v1 | 256 | False | 43,082,496 | 31,235 | 0.0656 | 1.44 | 6.3355 / 4.8219 |
| v1 | 256 | True | 43,796,736 | 31,170 | 0.0657 | 1.45 | 6.3355 / 4.8280 |
| v1 | 512 | False | 43,279,104 | 34,741 | 0.1169 | 2.29 | 6.2995 / 4.7691 |
| v1 | 512 | True | 43,993,344 | 34,097 | 0.1191 | 2.31 | 6.2995 / 4.7807 |
| v1 | 1024 | False | 43,672,320 | 34,412 | 0.2322 | 4.04 | 6.3884 / 4.6834 |
| v1 | 1024 | True | 44,386,560 | 33,903 | 0.2357 | 4.05 | 6.3884 / 4.6823 |
| v3-edge | 256 | False | 19,284,480 | 57,754 | 0.0355 | 0.84 | 6.2090 / 4.8348 |
| v3-edge | 256 | True | 19,760,640 | 56,296 | 0.0364 | 0.85 | 6.2090 / 4.8389 |
| v3-edge | 512 | False | 19,415,552 | 57,972 | 0.0701 | 1.42 | 6.2058 / 4.8156 |
| v3-edge | 512 | True | 19,891,712 | 57,085 | 0.0712 | 1.43 | 6.2058 / 4.8026 |
| v3-edge | 1024 | False | 19,677,696 | 55,868 | 0.1430 | 2.61 | 6.3143 / 4.7459 |
| v3-edge | 1024 | True | 20,153,856 | 55,063 | 0.1451 | 2.62 | 6.3143 / 4.7158 |

## Candidate effective batch and optimizer comparison

Context 512, microbatch 32, accumulation 4, effective batch 128:

| Model | MTP | Unfused tokens/s | Fused tokens/s | Unfused step s | Unfused GPU peak GiB |
|---|:---:|---:|---:|---:|---:|
| v1 | False | 38,005 | 38,176 | 1.711 | 7.52 |
| v1 | True | 37,567 | 37,322 | 1.731 | 7.54 |
| v3-edge | False | 60,990 | 61,172 | 1.066 | 4.90 |
| v3-edge | True | 59,549 | 57,894 | 1.092 | 4.91 |

Differences in fused/nonfused timing are small relative to this short protocol. Keep fused=False by default; no reliable acceleration claim is made. MTP adds 714,240 parameters to Standard and 476,160 to Edge, and modest training overhead here. It adds no parameters to the exported primary model. Context-512 baseline sizes are 43,279,104 and 19,415,552 parameters respectively. Their FP32 weight payloads are approximately 165.1 and 74.1 MiB before format overhead; these are arithmetic sizes, not measured quantized artifacts. Actual serialized tiny export size is in smoke evidence.

## Estimated capacity, not sustained measurements

The following extrapolates the unfused effective-batch-128 rates with no validation/checkpoint/thermal overhead. Parentheses reserve an illustrative 20% for overhead/contention. The reserve is an assumption, not a measured duty cycle. Neither table is a recommendation to train for that many tokens.

| Model | MTP | 4h million tokens (80%) | 8h million tokens (80%) | 12h million tokens (80%) |
|---|:---:|---:|---:|---:|
| v1 | False | 547.3 (437.8) | 1,094.6 (875.6) | 1,641.8 (1,313.5) |
| v1 | True | 541.0 (432.8) | 1,081.9 (865.5) | 1,622.9 (1,298.3) |
| v3-edge | False | 878.3 (702.6) | 1,756.5 (1,405.2) | 2,634.8 (2,107.8) |
| v3-edge | True | 857.5 (686.0) | 1,715.0 (1,372.0) | 2,572.5 (2,058.0) |

Training has only 21.449M unique cached tokens. Four-hour throughput capacity therefore represents many passes; blindly filling an overnight budget could overfit. Validation/checkpoint cost and sustained thermals require a longer pilot to refine these estimates. Surface inference speed cannot be inferred from these GPU training rates. Dataset density is 37.2921 tokens/musical second on average, with pieces of variable density.

## Correctness and bounded training evidence

The deterministic synthetic MTP overfit experiment ran 100 BF16 GPU steps. Primary loss fell from 2.725932 to 0.000360; t2/t3 final losses were 0.000238/0.000214. This checks optimization and target learnability, not musical quality.

Tiny real-MAESTRO smoke runs use 2 layers, 64 hidden, 2 heads, context 64, microbatch 32, accumulation 2, BF16 and 20 steps. Both processed exactly 81,806 nonpadding tokens, use the same split/order, and finish a full official validation pass. Full logs and configuration are retained.

| Tiny run | First training t1 | Final training t1 | Full validation t1 | Primary perplexity | MIDI sample parses |
|---|---:|---:|---:|---:|:---:|
| baseline | 6.1450 | 5.7645 | 5.7543 | 315.55 | True |
| mtp | 6.1450 | 5.7681 | 5.7584 | 316.84 | True |

Resuming the GPU baseline from step 10 produced bit-identical final parameters to the uninterrupted 20-step run, with matching final validation loss. The unit test separately verifies exact CPU resume with dropout enabled. Test output records the full pass count and the CUDA capability warning. Tests cover token round-trip, full-cache integrity, target alignment for all horizons, EOS/PAD boundaries, causal attention, validation mode restoration, gradients, overfitting, BF16, caching and deterministic generation.

Four matched validation prompts and seeds 42–45 were evaluated per tiny export on the ARM64 CPU. Full timing, loading, process peak memory, token errors, repetition, pitch/duration diversity and decoder results are in smoke-evidence.json. These are tiny-model diagnostics, not Surface or final-model deployment measurements. Some grammatically incorrect generated tokens are tolerated by the decoder. File parse success does not establish a good musical continuation.

No heldout test loss was measured during tuning; the test split remains reserved for final evaluation. No trained Standard/Edge sample quality or Intel quantization performance is available. The evaluation CLI can compute full primary validation/test loss and multiple matched MIDI prompts for later experiments.

## Proposed settings for review

Start with the configured V1/V2 matched 1,000-step pilot (~65M input tokens, roughly three passes), not an entire overnight allocation. Use context 512, stride 511, batch 32, accumulation 4, AdamW at 3e-4 down to 3e-5, weight decay 0.1, clipping 1.0, BF16, SDPA, dropout 0.1 and seed 42. Warmup is 20 optimizer steps (2% of this token budget, approximately 1.3M input tokens); cosine duration is derived from the same 1,000-step budget. Evaluate/checkpoint every 250 steps, preserve the best primary validation loss and use a soft four-hour safety cap. Expected training-only duration from this short benchmark is approximately half an hour for Standard; evaluation/checkpoint and thermal overhead extend it. No such pilot has been launched.

Keep V2 identical except for weights [0.3, 0.1]. Compare at equal processed tokens, not different wall-clock cutoffs. V3 uses hidden 512/8 heads with the same data/objective and 19.4M primary parameters. Assess the pilot's validation trajectory and samples before increasing the token budget or changing regularization. A longer overnight budget must be recalculated from measured sustained throughput and selected token exposure; it is not prescribed by available wall time. Review official metadata overlaps before making composition-disjoint evaluation claims.
