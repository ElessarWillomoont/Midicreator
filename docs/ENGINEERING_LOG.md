# Engineering log — 2026-12-03 (Europe/Paris)

## Provenance and scope

The author supplied the scientific objectives, Standard/Edge architectures, proposed training settings, MTP horizons and loss weights, target devices, required deliverables and the review gate before overnight training. Codex made and implemented the remaining engineering decisions and executed the measurements recorded in this repository. No other dataset was introduced and no overnight run was launched.

The workspace was empty. Cloned https://github.com/ElessarWillomoont/Midicreator and recorded original HEAD `00b15701799ef54c7db4a3cb9d9f85f6e185a999`, then created `research/training-v2`. There was no pre-existing local work to preserve. Read the full file inventory and the current training/preprocessing, tokenizer, inference, PyQt UI and archived implementations. Historical source, assets and tracked example MIDI remain intact. The linked public historical checkpoint was downloaded and hashed outside Git without loading pickle code.

## Findings and implementation

Confirmed the double-shift objective, 31-token actual inputs, stride-one Python-list expansion, configured 10% selection, 0.005 learning rate, 4,000 epochs, and training-mode restoration bug. File splitting precedes windows, so direct adjacent-window leakage was not present. Unseeded composition splitting and missing mask handling are separately documented risks. Frontend typo, device and uniform-logit replacement defects mean a training-only explanation of historical repetition is incomplete.

Built a separate `training_v2` package rather than modifying V0/checkpoint interfaces. Retained GPT-2 and its tied primary head. Implemented the shift explicitly once per horizon, individually masked MTP losses, memory-mapped piece-local slicing, deterministic sampling/resume, BF16, validation, finite checks, budgets, atomic checkpoints, primary-only export, cache-aware generation and MIDI evaluation. Configs isolate baseline/MTP/Edge; tiny is a development fixture. No larger architecture, full DeepSeek MTP, speculative decoder or FP8 requirement was introduced.

## Debugging and deviations

- The default filesystem sandbox failed before commands could execute (`bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`). Approved unsandboxed tool execution was used for repository work. No unrelated GPU process was stopped.
- The host had Python 3.12.3 but no importable PyTorch, Transformers or MidiTok, and Docker access was unavailable. Created a local venv. PyPI's ARM64 torch wheel was CPU-only; replaced it with the official torch 2.9.1 CUDA13 ARM64 wheel. No lengthy compilation or changes to existing model services were needed.
- PyTorch warns that this wheel advertises GPU capability only through 12.0, while GB10 is 12.1. Actual CUDA/BF16 kernels pass tests and throughput runs. Retain this warning as a compatibility limitation.
- Loading the original tokenizer with newer MidiTok initially produced 467 IDs instead of 465. Identified inclusive pitch endpoints and adjusted only the V2 config. Exact dictionary equality with the historical vocabulary is tested. Preliminary 467-ID smoke artifacts under `runs/tiny` are excluded from final evidence.
- An early round-trip assertion failed because MidiTok mutates a token sequence while decoding. Capture token IDs before conversion; exact token round-trip then passes on a genuine MAESTRO piece. Raw controller/timing equality is not claimed.
- Initial split validation found official equal composer/title strings across splits. Preserve official v3 metadata and record all overlaps in the report. Do not silently remove or reassign examples. No duplicate MIDI bytes or source paths were found. These overlaps constrain composition-disjoint claims.
- One benchmark attempt started before the rebuilt manifest existed; it failed without training. Final experiments wait for a complete manifest.
- Benchmark data order was made independent of auxiliary-head initialization using an explicit DataLoader generator. Final matched baseline/MTP benchmarks use identical nonpadding token counts. Early timing files were replaced by the final matrix. Accumulation uses valid-target weights, including piece tails.
- Added atomic token-cache writes and recovery from interrupted cache entries. Dataset/cache/checkpoint files remain outside Git; metadata and scripts are tracked.

## Measurement policy

All reported measurements come from JSON evidence, test output and bounded runs; extrapolated time budgets are marked estimates. Benchmarks include two warmup optimizer steps before timing. Existing inference services occupy substantial unified memory and remain a possible source of contention. Short warm benchmarks do not establish sustained thermal throughput. Training loss changes on different sampled batches do not constitute an overfitting or quality result. A separate deterministic synthetic overfit experiment verifies optimization. Tiny real-data samples are parse/grammar diagnostics only.

`docs/test-results.txt`, `benchmark*.json`, `overfit-evidence.json`, `signal-evidence.json`, `smoke-evidence.json` and the generated reports record the final evidence. Sample MIDI/SVG files and high-precision checkpoints remain under ignored `runs/`. The public original checkpoint checksum is in `historical_checkpoint.json`.

## Deferred work

No trained Standard/Edge musical-quality comparison, listening study, Surface benchmark, ONNX export, OpenVINO conversion validation, FP8/QAT integration, sustained overnight throughput run or real Disklavier/UI integration has been executed. Optional OpenVINO PTQ tooling is preparatory. Compilation and additional worker tuning were considered but left out until profiling a sustained run justifies their overhead. Final benchmark and dataset review must precede overnight training. See TRAINING_V2.md and BENCHMARK_REPORT.md for proposed settings and limitations.

## GitHub synchronization

A development-branch dry-run push failed with `fatal: could not read Username for 'https://github.com': terminal prompts disabled`. No usable HTTPS credential helper was configured and GitHub CLI was not installed. No authentication material was copied or exposed. The implementation and evidence are preserved in local commits; publishing requires the repository owner's GitHub credentials. Main was not modified or force-pushed.

A bounded CPU SIGTERM test stopped after three completed optimizer steps, returned exit code zero, and saved last.pt plus a primary export. The saved best-loss value is null in JSON because no validation had occurred before the signal. GPU checkpoint resume produced bit-identical final parameters. Final regression output records 13 passing tests.

## Additional tokenizer-efficiency experiment — 2026-12-03

The author requested preserving REMI while fitting native MidiTok BPE at 1024,
2048 and 4096 IDs on the official training split only, plus full efficiency/fidelity
analysis and a provisional Surface deployment recommendation. Codex implemented
and executed this experiment without launching full model training. The original
REMI cache is read only and its complete content inventory is checked before and
after. New tokenizers are versioned separately; compressed caches live outside Git.

BPE fitting uses sorted official training MIDI paths and static base vocabulary,
not heldout sequences. Piece-level BPE permits merges across bars within a piece;
BOS/EOS are added after compression and never enter learned merges. Preserving
native saved artifacts and corpus/model SHA-256 provenance is necessary because
model weights cannot be interpreted with a different merge vocabulary.

Found a required inference change: constructing a default TokSequence from learned
IDs does not reliably mark it as BPE. Numeric IDs below 465 are ambiguous. Added
explicit expansion before MIDI decoding and before grammar checks, normalized
grammar errors per base event, and bound model exports/evaluation to tokenizer
fingerprints. Unit tests cover the low-ID case, round-trip, special tokens, causal
and MTP labels, cache rollover and primary-only export. Full-corpus round-trip
and bounded real-BPE integration results are recorded in the tokenizer report.

The Surface recommendation is provisional and based on measured validation
compression plus a transparent parameter/weight-stream estimate. Tokenizer CPU
throughput is measured on ARM64 DGX Spark; Intel generation and quantization
performance remain unmeasured. Raw token loss/perplexity and equal model-token
budgets cannot be compared directly across vocabularies.

Context-span cross-check caught differing MidiTok encoder and decoder tick
resolutions (for example 8 vs 16 ticks/quarter). Initial unnormalized onset spans
were too short. Corrected the encoder-to-decoder tick scaling before tempo-map
integration, added a deterministic test, and recomputed only the affected context
statistics. Compression, token frequencies, fit times, throughput and exact MIDI
fidelity checks were unaffected. The final report uses corrected coverage.

## Final training preparation and mandatory two-piece diagnostic — 2026-12-03

The author selected a single 12-layer/1024-hidden/16-head/context-2048 GPT-2 with
BPE 4096 and the existing weighted t+1/t+2/t+3 MTP objective. The updated maximum
window is 13 hours BF16 pretraining plus one hour posttraining/QAT, replacing the
earlier eight-hour duration. Codex prepared the standalone pipeline but did not
launch formal training or full QAT.

Actual counts are 157,448,192 primary and 165,836,800 including auxiliary heads.
An initial batch-4/accumulation-4 measurement revealed padding reduced valid-token
batch size. One adjustment to batch 2 / accumulation 9 measured 33,429 valid
input tokens/step, 10,674 tokens/s, 3.132 seconds/step and 39.32 seconds/full
validation. No architecture sweep was conducted. The overhead-aware 14-hour plan
allows 13,647 steps and 409 warmup steps, with reserved save/export time and
explicit wall deadlines; convergence can stop it earlier.

The two complete official training performances are Bach BWV 885 (317 BPE tokens)
and Grieg Op.38/7 Waltz (848). The full final architecture intentionally memorized
them in 100 steps / 20.85 seconds. Diagnostic dropout and decay were zero, seed
12345; shared right padding was trimmed to 848 input positions without reducing
the architectural 2048-position capacity. Formal initialization remains separate
(seed 42, normal regularization). Both greedy and sampled 128-token continuations
match the corresponding references exactly. All primary/auxiliary losses and
per-piece accuracy, rhythm/pitch diversity, repetition, gradients and MIDI files
are recorded. This demonstrates memorization, not generalization. Continuation
MIDI clips use event-onset boundaries with the correct encoder/decoder tick scale.
Standard Matplotlib figures are generated from saved raw curves. No synthesizer
or SoundFont was available, so no audio infrastructure was added.

Installed Intel conversion dependencies in a separate venv inheriting the pinned
training packages; the training environment was not upgraded. Native group-wise
FQ is rejected by NNCF. FQ-LoRA compressed/backpropagated on a small architecture-
equivalent backend probe after correcting rank and adding a pure-Python TorchAO
wheel, but the stripped GPT-2 attention Conv1D graph fails OpenVINO Transpose/
Reshape compilation. The pipeline therefore uses the author's explicit supported
PTQ fallback rather than pretending fake quantization is efficient INT4 inference.
No experimental dependency compilation or one-hour QAT was attempted. The full
157M diagnostic model successfully exports to actual INT4 and INT8 OpenVINO IR,
with cached inference and matched validation probes. These ARM64 CPU results are
not Surface measurements and not final-model quality estimates.

Added early-stop state persistence, independent MIDI intervals, latest/best/
retained checkpoints, atomic state, per-run locks passed to subprocesses, PID
ownership checks, phase-aware resume and an absolute elapsed window including
resume downtime. Formal launch dependencies and paths are persistent, not Codex
session files. SHA-256 checks cover the frozen manifest, tokenizer and each token
cache. Critical policy/phase-resume tests use mocks or small fixtures; no formal
model training is hidden inside infrastructure verification. See the final guide,
smoke report, backend-capability JSON and test output for evidence and limitations.
