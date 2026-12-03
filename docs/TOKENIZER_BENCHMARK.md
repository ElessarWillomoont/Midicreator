# REMI and native BPE tokenizer benchmark

Measured on 2026-12-03. No full model training was launched. The original 465-ID REMI tokenizer and cache remain the baseline.

## Method and provenance

MidiTok 3.0.6.post1 native `REMI.train(vocab_size=..., model="BPE", files_paths=..., min_frequency=2)` trained independent 1024, 2048 and 4096 vocabularies. Each receives only the 962 official MAESTRO v3 training MIDI files, sorted by source path. Training paths are checked against the official CSV and source SHA-256 values; `tokenizer/bpe/training_sources.json` records the full corpus. Validation/test pieces are used only after fitting to describe compression, fidelity and throughput. The deployment recommendation uses validation statistics, not test statistics.

The REMI configuration, including tempo/velocity/chord settings and historical 465 base IDs, is preserved. BPE uses `encode_ids_split="no"`: merges may cross bars within one performance, but never cross pieces. BOS/EOS are excluded during fitting and compression, then added once per piece. PAD/BOS/EOS/MASK remain independent IDs 0/1/2/3; every vocabulary expansion is checked for embedded special tokens. The full base alphabet remains available even when unused. This is native symbolic-token BPE, not BPE over MIDI file bytes.

Baseline cache content inventory before and after the entire experiment: `a02bd635682d304013f4d93c3434e6e2b479cc91237b9d9a33471cbd785d49e6`. Preservation check: **True**. Learned tokenizers are versioned in `tokenizer/bpe/`; separate caches and per-piece manifests are under `../midicreator-data/bpe/cache-N/`. Existing cache files were never rewritten. Each BPE manifest carries its own tokenizer SHA-256, source/split metadata and training provenance.

MAESTRO source and CC BY-NC-SA 4.0 attribution are documented in `docs/DATASET_REPORT.md`. Full measurements, all split-wise token frequencies (including zero counts), environment, corpus hash, timing repetitions and fixed probe paths are in `docs/tokenizer-benchmark.json`. Training itself and timings were measured on the DGX Spark ARM64 host, not on the Surface Pro 8.

## Compression and autoregressive step requirements

Counts include BOS/EOS. Compression is baseline tokens / candidate tokens; reduction is 1 - candidate / baseline. Density uses total official musical duration (715,151.55 seconds), not CPU/GPU runtime. For streaming generation at average corpus density, at least the listed model-token steps/s are required; a 2x margin is an illustrative engineering target, not a latency guarantee.

| Tokenizer | Actual vocab | Train tokens | Validation tokens | Test tokens | Total tokens | Compression | Reduction | Tokens / musical s | 2x step/s target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| remi | 465 | 21,449,032 | 2,427,329 | 2,793,142 | 26,669,503 | 1.000x | 0.00% | 37.292 | 74.584 |
| bpe-1024 | 1,024 | 14,955,562 | 1,702,927 | 1,940,586 | 18,599,075 | 1.434x | 30.26% | 26.007 | 52.014 |
| bpe-2048 | 2,048 | 12,892,590 | 1,466,860 | 1,672,864 | 16,032,314 | 1.663x | 39.89% | 22.418 | 44.836 |
| bpe-4096 | 4,096 | 11,219,280 | 1,273,824 | 1,450,851 | 13,943,955 | 1.913x | 47.72% | 19.498 | 38.996 |

Per-piece density varies; validation p95 densities and per-split averages are retained in JSON. These are averages over pieces, not subsecond burst requirements. A merged token can emit several simultaneous notes or several musical events; average steps/s does not bound worst-case scheduling latency.

## Musical time within a context

Two different quantities are reported. The first is C / corpus token density, an estimate using full piece duration. The second is measured onset-span coverage: full windows of C model tokens at stride C-1 are expanded into the original REMI event indices; their maximum minus minimum event onset time is measured using the quantized baseline tempo map. Encoder timestamps are rescaled from their actual preprocessed ticks-per-quarter to the decoder resolution before tempo-map integration. It includes silence between onsets but excludes final note tails. BOS/EOS anchor to the neighboring onset. Partial terminal windows are excluded. This is not a claim that every standalone window can decode without its preceding metrical state.

| Tokenizer | Estimated seconds @256 | @512 | @1024 |
|---|---:|---:|---:|
| remi | 6.86 | 13.73 | 27.46 |
| bpe-1024 | 9.84 | 19.69 | 39.37 |
| bpe-2048 | 11.42 | 22.84 | 45.68 |
| bpe-4096 | 13.13 | 26.26 | 52.52 |

Measured validation-window onset spans (median [p05, p95], seconds):

| Tokenizer | Context 256 | Context 512 | Context 1024 |
|---|---:|---:|---:|
| remi | 5.57 [2.78, 16.66] | 11.56 [5.75, 31.91] | 23.62 [12.18, 61.36] |
| bpe-1024 | 8.53 [4.27, 21.46] | 17.44 [9.03, 41.87] | 35.93 [19.04, 77.37] |
| bpe-2048 | 9.83 [4.76, 25.29] | 20.16 [10.02, 47.80] | 41.83 [21.52, 90.55] |
| bpe-4096 | 11.50 [5.75, 28.63] | 23.62 [12.31, 54.27] | 47.74 [25.85, 104.27] |

## Tokenizer CPU throughput

All configurations use the same 24 complete pieces: eight per split, evenly spaced through each split’s sorted sequence-length distribution. Each timing uses one unmeasured warmup pass then three repetitions; tables use the median corpus time, not the fastest trial. MIDI encoding includes reading/parsing warm-cache MIDI, REMI conversion and optional native BPE. Detokenization includes BPE expansion and Score reconstruction but excludes writing MIDI to disk. Musical-seconds/s supports comparison across vocabulary sizes; model-tokens/s alone does not. These measurements are not neural inference throughput.

| Tokenizer | Encode files/s | Decode files/s | Encode model tokens/s | Decode model tokens/s | Encode musical s/s | Decode musical s/s | BPE fitting s |
|---|---:|---:|---:|---:|---:|---:|---:|
| remi | 15.90 | 69.91 | 358,397 | 1,575,592 | 9,293.5 | 40,856.4 | — |
| bpe-1024 | 14.72 | 77.50 | 232,157 | 1,222,040 | 8,603.9 | 45,289.7 | 72.09 |
| bpe-2048 | 14.66 | 79.17 | 200,256 | 1,081,479 | 8,567.7 | 46,269.8 | 80.41 |
| bpe-4096 | 14.75 | 80.59 | 174,672 | 954,248 | 8,620.9 | 47,096.7 | 90.23 |

Full-corpus cached REMI-to-BPE encoding and BPE-to-REMI expansion times are recorded separately in JSON. Those exclude MIDI parsing, disk cache writes, and subsequent MIDI reconstruction; they are single corpus passes, not repeated throughput estimates. The full MIDI throughput probes above are the primary preprocessing/decode comparison.

## Reconstruction fidelity and vocabulary use

Every one of the 1,276 pieces is checked for exact BPE-to-base-ID equality and byte-identical serialized MIDI relative to decoding the existing REMI cache with the same library. These checks cover all splits. This adds no loss beyond the existing REMI quantization and disabled controller features; it does not reconstruct raw MAESTRO MIDI losslessly. Whole-sequence MIDI encoding is also checked against cached encodings on every timing probe.

| Tokenizer | Exact base IDs / pieces | Exact baseline MIDI / pieces | Train-used IDs | All-split-used IDs | All-split utilization |
|---|---:|---:|---:|---:|---:|
| remi | 1276/1276 | 1276/1276 | 296 | 297 | 63.87% |
| bpe-1024 | 1276/1276 | 1276/1276 | 853 | 854 | 83.40% |
| bpe-2048 | 1276/1276 | 1276/1276 | 1877 | 1878 | 91.70% |
| bpe-4096 | 1276/1276 | 1276/1276 | 3924 | 3925 | 95.83% |

The unused alphabet entries are preserved rather than removed after looking at heldout data. BOS and EOS each occur 1,276 times; PAD and MASK do not occur in unpadded caches. Split-specific full distributions include every ID, so learned-token rarity, unused entries and train/validation frequency shifts can be inspected without re-tokenizing.

## Model overhead and deployment estimates

Actual parameter counts use the existing GPT-2 implementation on meta tensors, context 512. The primary embedding/output weight is tied, so increasing vocabulary adds hidden_dimension × Δvocab primary parameters, not twice that amount. Two untied MTP heads add another 2 × hidden_dimension × vocab during training and are excluded from deployment export.

| Tokenizer | Standard primary parameters (increase) | Edge primary parameters (increase) | Standard with MTP | Edge with MTP | Edge FP32 / INT8 / INT4 weight MiB (estimate) |
|---|---:|---:|---:|---:|---:|
| remi | 43,279,104 (+0) | 19,415,552 (+0) | 43,993,344 | 19,891,712 | 74.06 / 18.52 / 9.26 |
| bpe-1024 | 43,708,416 (+429,312) | 19,701,760 (+286,208) | 45,281,280 | 20,750,336 | 75.16 / 18.79 / 9.39 |
| bpe-2048 | 44,494,848 (+1,215,744) | 20,226,048 (+810,496) | 47,640,576 | 22,323,200 | 77.16 / 19.29 / 9.64 |
| bpe-4096 | 46,067,712 (+2,788,608) | 21,274,624 (+1,859,072) | 52,359,168 | 25,468,928 | 81.16 / 20.29 / 10.14 |

The quantized sizes are arithmetic payload estimates. Runtime metadata, unquantized layers, packing, buffers and KV cache add memory; no OpenVINO/ONNX conversion or Surface speedup was measured here. At fixed context, FP32 batch-one KV payload is unchanged by vocabulary: Standard 18 MiB and Edge 12 MiB at context 512 (2×layers×context×hidden×4 bytes); halve this for BF16/FP16 cache. BPE also allows a shorter token context for the same musical duration, if a later experiment chooses to exploit it.

A rough deployment-work proxy assumes every decode step reads each Edge primary weight once; INT8 payload × validation density gives a bandwidth requirement. This is not a hardware performance model: matrix work, cache reuse, weight packing, activation precision, vocabulary projection, KV traffic and sampling affect actual latency. It is used only as a transparent tie-breaker after compression/fidelity checks.

| Tokenizer | Validation model steps/s | Edge INT8 weight-stream proxy GB/s | Edge output projection MACs / musical s |
|---|---:|---:|---:|
| remi | 34.703 | 0.6738 | 8,262,045 |
| bpe-1024 | 24.346 | 0.4797 | 12,764,445 |
| bpe-2048 | 20.971 | 0.4242 | 21,989,966 |
| bpe-4096 | 18.211 | 0.3874 | 38,192,256 |

## Recommendation for Surface Pro 8

Use **BPE 4096** as the provisional deployment candidate, retaining REMI as the scientific baseline. Among the requested BPE vocabularies it minimizes the stated Edge weight-stream proxy on validation data. It requires 18.21 model steps per musical second on validation, versus 34.70 for REMI, while adding 1,859,072 tied primary parameters. Its measured validation context coverage, utilization and lossless baseline reconstruction are listed above.

This is a tokenizer-efficiency recommendation, not an experimentally established best musical model or fastest Surface runtime. Validate the shortlisted Edge model with native FP32 and INT8/INT4 PTQ on the actual i7-1185G7, using the same musical prompts, CPU-thread settings and generation duration. Check time to first token, sustained generation, burst latency, grammar errors and listening quality. A smaller vocabulary can still win if runtime output projection or memory behavior dominates. The Surface ISA/cache specifications supplied by the author were not re-measured here.

## Causal training, MTP and checkpoint compatibility

BPE caches use the existing piece-local dataset and unshifted labels. Each causal horizon predicts the next BPE token; it therefore covers a variable number of base events and musical seconds. Padding remains -100 in labels; EOS is supervised only within its piece. Checkpoints bind to the complete cache manifest and tokenizer fingerprint. Models trained with one vocabulary or merge set cannot reuse baseline checkpoints or a different BPE tokenizer, even when vocabulary sizes match. Primary export bundles `midi_tokenizer.json` and stores its fingerprint in the HF configuration. Inference explicitly expands learned IDs, including ambiguous sequences whose IDs all happen to be below 465, before MIDI/grammar analysis.

Bounded compatibility evidence is in `docs/tokenizer-compatibility.json`: baseline and MTP forward/backward training, HF versus explicit primary-target alignment, full validation, per-horizon losses, EOS/PAD handling, cached generation, MIDI samples, primary-only export, and exact checkpoint resume with auxiliary heads. This is a correctness check, not a tokenizer-quality comparison. Unit tests additionally cover low-ID ambiguity, vocabulary identity mismatches and synthetic MIDI round-trip. No full Standard/Edge model was trained.

For subsequent research, report both processed model tokens and underlying REMI/musical exposure. Equal optimizer steps or model-token counts across vocabularies do not isolate tokenizer effects: BPE changes context duration, parameter count and supervision granularity. Raw cross-entropy/perplexity per token is not comparable across different vocabularies. Retain paired prompts, data splits, seeds and musical-duration budgets, and evaluate normalized likelihood and decoded music separately. Continue preserving the original official metadata composition-overlap caveat.

## Reproduction

```bash
python -m training_v2.tokenizer_benchmark --reuse-trained
python -m pytest -q tests/test_training_v2.py tests/test_bpe.py
python -m scripts.tokenizer_compatibility
python -m scripts.tokenizer_report
```

The benchmark refuses an existing output experiment directory and never overwrites tokenizer artifacts. `--reuse-trained` verifies the saved model/corpus hashes in `tokenizer/bpe/provenance.json` before analyzing the committed native BPE models. Fitting times then describe their original fit, not the current analysis. To repeat fitting, omit `--reuse-trained` and select fresh `--output` and `--artifacts` destinations and a separate `--report` JSON path. Saved tokenizer artifacts should normally be reused rather than retrained for a model experiment. Optional `configs/bpe-N-v1.yaml`, `bpe-N-v2.yaml` and `bpe-N-edge.yaml` select each cache. They are preparatory only and were not launched. Do not start full training until the tokenizer choice and experimental exposure budget have been reviewed.

## References

Huang, Yu-Siang, and Yi-Hsuan Yang (2020). *Pop Music Transformer: Beat-based Modeling and Generation of Expressive Pop Piano Compositions*. ACM Multimedia. DOI: [10.1145/3394171.3413671](https://doi.org/10.1145/3394171.3413671); [author preprint](https://arxiv.org/abs/2002.00212). REMI provides the metrical event representation used as this experiment’s baseline.

Fradet, Nathan, Nicolas Gutowski, Fabien Chhel, and Jean-Pierre Briot (2023). *Byte Pair Encoding for Symbolic Music*. EMNLP, 2001–2020. DOI: [10.18653/v1/2023.emnlp-main.123](https://doi.org/10.18653/v1/2023.emnlp-main.123); [ACL Anthology](https://aclanthology.org/2023.emnlp-main.123/). This motivates applying learned merges to symbolic event sequences; this experiment does not claim to reproduce its generation-quality findings.

The author requested the three vocabulary sizes, efficiency/fidelity measurements, Surface recommendation and no-full-training constraint. Codex implemented the benchmark, representation-aware decoding, tests, native BPE fitting, measurements and this report.

Regression test result: `19 passed, 1 warning in 3.62s`. The previously documented PyTorch GB10 architecture warning remains.
