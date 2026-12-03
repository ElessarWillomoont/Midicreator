# Two-piece final-architecture smoke test

The full final model has **157,448,192 primary parameters** and **165,836,800 including MTP**. It trained only on the two official training files below for **100 optimizer steps / 20.85 seconds** (31.07 seconds including initial evaluation, generation and saving). No formal model training or full QAT was launched.

The architecture retains 12 layers, hidden 1024, 16 heads, positional context 2048, BPE 4096 and MTP weights 0.3/0.1. Both complete diagnostic pieces fit within the context; shared right padding was trimmed to 848 tokens for compute efficiency. Diagnostic-only differences: dropout=0, weight decay=0, batch=2 complete pieces, no gradient accumulation, seed=12345, no augmentation, peak LR=2e-4 and early diagnostic success after three checks with both accuracies above 99.5% and primary NLL below 0.04. Formal training independently initializes seed=42 and restores dropout/decay=0.1.

| Objective | Initial NLL | Final NLL |
|---|---:|---:|
| t1 | 8.539016 | 0.001864 |
| t2 | 8.498628 | 0.002851 |
| t3 | 8.537964 | 0.005544 |

![Measured training curves](examples/two-piece/loss_curves.png)

| Piece | Teacher-forced accuracy | Greedy continuation accuracy | Sampled continuation accuracy |
|---|---:|---:|---:|
| A | 99.684% | 100.0% | 100.0% |
| B | 100.000% | 100.0% | 100.0% |

Each prompt contains 64 BPE tokens; its reference continuation is the next 128. Both cached greedy generation and sampled generation (seed 42, temperature 0.8, top-k 20, top-p 0.9) reproduce all 128 reference tokens for both prompts. The pieces produce distinct continuations. All four full generated MIDIs decode with zero base-event grammar errors. The continuation-only 2/4/8-gram repetition ratios are all zero, matching these ground-truth excerpts; maximum identical-token run is one. Those excerpt statistics provide no evidence of a pathological loop, and are not a rule that legitimate musical repetition should be penalized. Ground-truth musical patterns can repeat elsewhere.

Teacher-forced accuracy uses every valid next-token target in each complete piece, including EOS. Different initial contexts can impose unavoidable ambiguity after BOS. Existing deterministic tests verify exactly one shift and future-horizon PAD masks; all gradients were finite and clipped. This test proves the implementation can memorize and condition on two pieces. It does **not** prove generalization, final musical quality or long-horizon loop resistance.

Standalone continuation MIDIs are clipped at the first new event onset, using the encoder-to-decoder tick scale. Full prompt-plus-continuation files are also provided to preserve metrical context. Original MIDI contains the source performance; the REMI reference retains the established tokenizer quantization/controller limitations.

## Music A: Johann Sebastian Bach — Prelude and Fugue in G Minor, WTC II, BWV 885

Official source: `2011/MIDI-Unprocessed_22_R1_2011_MID--AUDIO_R1-D8_12_Track12_wav.midi`; 317 BPE tokens, 45.17 official musical seconds. Generated contextual excerpt: 77 notes, 26 pitches, 31 note durations.

[Original](examples/two-piece/original_A.mid) · [Prompt](examples/two-piece/prompt_A.mid) · [Ground truth continuation](examples/two-piece/ground_truth_continuation_A.mid) · [Greedy continuation](examples/two-piece/generated_A_greedy_continuation.mid) · [Sampled continuation](examples/two-piece/generated_A_sampled_continuation.mid)

[Ground truth with prompt](examples/two-piece/ground_truth_full_A.mid) · [Greedy with prompt](examples/two-piece/generated_A_greedy_full.mid) · [Sampled with prompt](examples/two-piece/generated_A_sampled_full.mid)

## Music B: Edvard Grieg — Lyric Piece in E Minor, “Waltz,” Op. 38 No. 7

Official source: `2014/MIDI-UNPROCESSED_21-22_R1_2014_MID--AUDIO_21_R1_2014_wav--2.midi`; 848 BPE tokens, 75.85 official musical seconds. Generated contextual excerpt: 92 notes, 17 pitches, 14 note durations.

[Original](examples/two-piece/original_B.mid) · [Prompt](examples/two-piece/prompt_B.mid) · [Ground truth continuation](examples/two-piece/ground_truth_continuation_B.mid) · [Greedy continuation](examples/two-piece/generated_B_greedy_continuation.mid) · [Sampled continuation](examples/two-piece/generated_B_sampled_continuation.mid)

[Ground truth with prompt](examples/two-piece/ground_truth_full_B.mid) · [Greedy with prompt](examples/two-piece/generated_B_greedy_full.mid) · [Sampled with prompt](examples/two-piece/generated_B_sampled_full.mid)

No suitable synthesizer/SoundFont was installed, so no WAV/MP3 was rendered and no audio infrastructure was added. Open the MIDI files in your usual DAW or piano player. [Diagnostic configuration](examples/two-piece/smoke_config.yaml), [raw curves](examples/two-piece/loss_curves.csv), and `two-piece-smoke.json` contain the reproducible evidence. The large checkpoint is `runs/two-piece-final/smoke.pt`; it is excluded from Git and cannot be used by the formal pipeline resume command.
