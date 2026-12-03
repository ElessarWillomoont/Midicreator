# Training V2 research handoff

Author requirements: the architecture candidates, initial hyperparameters, MTP horizons and loss weights, target devices, comparison design, and the instruction to defer overnight training came from the project author. Codex implemented the code, tests, dataset reconstruction, audit, short experiments and documentation. No claim of musical improvement or MTP benefit is supported yet.

## Historical source audit

Original commit: `00b15701799ef54c7db4a3cb9d9f85f6e185a999`. Original source and archives remain unchanged. V0 can be reproduced by checking out that commit in a separate worktree. No historical checkpoint was tracked in Git. The README's public Google Drive checkpoint was downloaded separately and preserved outside Git, without unpickling it; see `historical_checkpoint.json`.

| Finding | Evidence and consequence |
|---|---|
| Double shift, confirmed | `model_training/preprocess.py` returns input `tokens[:-1]`, labels `tokens[1:]`. GPT2LMHeadModel shifts labels internally again: hidden position t is supervised with original token t+2. |
| Short context, confirmed | `shared/config.py` sets MAX_LENGTH=32; actual input windows contain 31 tokens. |
| Learning rate, confirmed | `model_training/model_training.py` uses Adam at 0.005. It is a plausible contributor to unstable learning, not proof of the historical cause. |
| 10% selection, confirmed configuration | `PICK_RATIO=0.1`; random selection script samples each partition. Historical executed subset cannot be established from source alone. |
| Memory and redundancy, confirmed | All stride-one windows are extended into a Python list in MusicDataset. |
| 4,000 epochs, confirmed | EPOCH_NUM=4000. No token or time budget. |
| Training mode bug, confirmed | model.train() runs once before the epoch loop. validate_model() calls eval() and never restores train mode. Dropout stays disabled after first validation. |
| Masks, confirmed omissions | Training supplies no attention mask or ignored label values. The current loader only emits full windows and drops short pieces, so padding contamination is a latent problem, not demonstrated on these windows. |
| Leakage risk, source evidence | Random unseeded file splits precede window creation, so the code does not directly split adjacent windows across sets. It ignores official composition splits and may put different performances of a composition in different splits. Historical overlap is unmeasured. |
| KV cache, confirmed unused | GUI generation recomputes the whole truncated context every step; does not reuse past_key_values. |
| Frontend defects, confirmed | `TARGET_LENTH` is misspelled; model/input device handling is incomplete. `adjust_logits_for_structure` replaces allowed logits with zero after setting others to -Inf, giving uniform probabilities in hard-coded classes. This destroys learned probabilities and independently undermines generation. MIDI private API use is brittle. |

These defects support hypotheses about repetitive historical generation; there is no controlled causal attribution, historical loss reconstruction or V0 quality baseline yet. The original PyQt/Disklavier UI is preserved; V2 provides a separate tested CLI rather than claiming hardware/UI integration was validated.

## Dataset and tokenizer decisions

MAESTRO identity is supported by DATASET_LOC, README and archived MAESTRO filenames. The exact historical release cannot be proven from those shared filenames. Reconstruction explicitly chooses official v3.0.0, MIDI only, under CC BY-NC-SA 4.0, using its published SHA-256. Official splits are preserved. Source/content duplicates are rejected; equal composer/title strings across official splits are reported, not silently moved. Such overlaps limit composition-disjoint claims. Metadata names are not a complete musical identity test.

MidiTok 3.0.6.post1 interprets pitch bounds inclusively, whereas the old configuration expected exclusive upper bounds. Loading the old config directly creates Pitch_109 and PitchDrum_88 and shifts IDs. `configs/tokenizer-v2.json` adjusts the upper bounds to 108 and 87. Tests assert the resulting vocabulary exactly equals all 465 entries in `shared/vocabulary/vocabulary.json`. The original config is unchanged. Tokenizer and Symusic versions are pinned; caches include a content/version fingerprint. Do not mix the preliminary 467-ID smoke artifacts with final 465-ID runs.

Each performance has one BOS and one EOS. PAD=0, BOS=1, EOS=2, MASK=3. NPY files hold complete int32 sequences. Piece counts and cumulative window counts are indexed in memory; slices are loaded through mmap. No window spans pieces. Default stride is context-1: the one-token overlap ensures a target at each window boundary. Loss targets are covered once at horizon one; shorter stride intentionally repeats targets. Terminal windows are right-padded; labels at PAD are -100. EOS is supervised, but there is no target beyond the piece. Fixed windows can cut REMI events; samples use complete-piece prompts, and no claim that every standalone window decodes is made.

## Objective and architecture

GPT-2 decoder, absolute positional embeddings, tied primary embedding/output weights, SDPA attention. The custom loss shifts exactly once for each horizon: logits[:, :-h] versus labels[:, h:]. MTP adds independent linear heads for horizons 2 and 3 weighted 0.3 and 0.1; this is lightweight future supervision, not DeepSeek-V3. Each loss is logged. Validation perplexity uses only primary next-token cross entropy, weighted by valid targets. Accumulation weights each microbatch by valid-target count separately per horizon, including partial accumulation groups.

V1: six layers, hidden 768, 12 heads. V2: identical V1 plus auxiliary heads. V3: six layers, hidden 512, eight heads. All heads have dimension 64. Context 256/512/1024 is supported at model construction; changing context changes learned positional embeddings and is not an exact resume. Tiny config is only a development fixture. Actual parameter counts are in BENCHMARK_REPORT.md. Llama/rotary or larger models were not selected because GPT-2 already supports the required cache and objective, preserving the intended scale and comparison.

## Training and resume

AdamW, cosine learning-rate schedule with floor, gradient clipping, configurable accumulation, BF16 autocast on supported hardware (FP32 master weights), finite-loss/gradient checks, JSONL logs, full validation, best and periodic checkpoints. YAML files accept flat --set key=value overrides. max_steps is the scheduler's optimizer-step/token budget; warmup defaults to 2% of those steps, clamped for tiny tests. Effective batch is microbatch times accumulation; nonpadding tokens depend on tails. Choose max_steps using measured throughput and an explicit token budget before a main run. Matching V1/V2 steps, batches, seeds and data order provides matching input-token budgets if both complete.

Checkpoints include model, auxiliary heads, optimizer, scheduler, next batch/epoch, counters, best loss, elapsed time and Python/NumPy/CPU/CUDA RNG state. Shuffle order is reconstructed from seed+epoch; DataLoader uses a separate RNG, so exact-resume tests do not perturb dropout. Manifest/config changes that affect the experiment are rejected. Only load trusted local checkpoints. last.pt saves at normal completion, budget stop or SIGINT/SIGTERM. Signals finish the current optimizer step. Nonfinite exceptions do not commit an incomplete step; recover from the last successful checkpoint. Wall budget counts cumulative training, validation and checkpoint time across resumes; it is a soft limit at optimizer boundaries and can overshoot by an evaluation/checkpoint cycle. Repeated interrupt/kill/power failure cannot guarantee a final save. Periodic snapshots remain recoverable.

Export contains only ordinary GPT2LMHeadModel primary weights. Generation uses KV caching until the positional context fills, then recomputes a sliding window with positions reset, avoiding invalid cache growth. BOS, PAD and MASK cannot be sampled. EOS terminates. Sampling parameters, prompts and seeds are recorded; MIDI parse success is distinct from grammar error rate and musical quality.

## Low precision and deployment

BF16 is tested on this GB10. CUDA PyTorch emits an advertised-architecture warning for SM12.1 (wheel advertises through 12.0); actual kernels, BF16 forward/backward and benchmarks execute successfully. Keep the warning in evidence, and revalidate a future NVIDIA-supported environment before long runs. The host had no accessible working PyTorch install; existing Docker access required unavailable permissions, so an isolated official CUDA13 ARM64 wheel was installed without touching existing NVIDIA services.

Transformer Engine, torchao, bitsandbytes, OpenVINO and ONNX Runtime availability is captured in benchmark environment metadata. No FP8/QAT acceleration result is claimed. NVIDIA documents FP8/Blackwell support in Transformer Engine, but library integration and GB10 performance remain experimental: https://docs.nvidia.com/deeplearning/transformer-engine/getting_started/index.html . Do not assume casting weights to FP8 implements FP8 training.

Surface deployment should start with the exported high-precision model and PTQ. `scripts/quantize_openvino.py` is an optional unexecuted INT8/INT4 weight-compression path using Optimum Intel. OpenVINO lists GPT-2 support: https://docs.openvino.ai/2026/documentation/compatibility-and-support/supported-models.html and compression guidance: https://docs.openvino.ai/2026/openvino-workflow/model-optimization-guide/weight-compression.html . Validate conversion, cached generation, vocabulary, primary loss, repetition and MIDI metrics on the actual Surface; the REMI tokenizer is not a text tokenizer and must be retained separately. ONNX Runtime dynamic INT8 is another candidate after exporting GPT-2 with past/present KV tensors; ONNX export/quantization was not executed: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html . INT4 is weight compression, not a promise of INT4 compute or faster inference. FP8 training acceleration and Intel INT8/INT4 deployment are different experiments. Preserve high-precision checkpoints; introduce QAT only after a measured PTQ quality regression. Surface AVX/VNNI capability and throughput are author-provided assumptions, not measured here.

## Review gate and remaining research

No overnight run has been launched. Review the official composition-overlap policy, benchmark estimates, token budget/overfitting exposure, precision warning and baseline sampling before selecting final runs. Do not compare V1/V2 solely at equal wall time. Hold out test performances for final evaluation and listening. Matching prompts and seeds are necessary but do not establish perceptual quality. A repeated n-gram ratio can reflect legitimate musical structure. Pedal features remain disabled for representation compatibility; round-trip is token/quantized-note preservation, not lossless raw-MIDI reconstruction. Dynamic data packing, FP8, compilation, speculative MTP and Disklavier UI migration are deferred.
