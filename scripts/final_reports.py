"""Render the measured diagnostic results and final operator handoff."""
import json
from pathlib import Path


def main():
 r=json.loads(Path('docs/two-piece-smoke.json').read_text());b=json.loads(Path('docs/final-benchmark.json').read_text());p=json.loads(Path('docs/final-budget.json').read_text())
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
 for key,label in [('t1','Primary t+1'),('t2','MTP t+2'),('t3','MTP t+3')]:
  axes[0].plot([0]+[v['step'] for v in r['history']],[r['initial_losses'][key]]+[v['losses'][key] for v in r['history']],label=label)
 axes[0].set(xlabel='Optimizer step',ylabel='Cross entropy (nats)',yscale='log',title='Two-piece training objective');axes[0].legend()
 for i,label in enumerate(('Music A','Music B')):axes[1].plot([v['step'] for v in r['history']],[v['accuracy'][i]*100 for v in r['history']],label=label)
 axes[1].set(xlabel='Optimizer step',ylabel='Teacher-forced accuracy (%)',title='Intentional memorization');axes[1].legend()
 for ax in axes:ax.grid(alpha=.2)
 for extension in ('png','svg'):fig.savefig(f'docs/examples/two-piece/loss_curves.{extension}',dpi=160)
 svg=Path('docs/examples/two-piece/loss_curves.svg')
 svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
 plt.close(fig)
 text=['# Two-piece final-architecture smoke test','',f"The full final model has **{b['parameters_primary']:,} primary parameters** and **{b['parameters_total']:,} including MTP**. It trained only on the two official training files below for **{r['steps']} optimizer steps / {r['training_seconds']:.2f} seconds** ({r['total_diagnostic_seconds']:.2f} seconds including initial evaluation, generation and saving). No formal model training or full QAT was launched.",'',
 'The architecture retains 12 layers, hidden 1024, 16 heads, positional context 2048, BPE 4096 and MTP weights 0.3/0.1. Both complete diagnostic pieces fit within the context; shared right padding was trimmed to 848 tokens for compute efficiency. Diagnostic-only differences: dropout=0, weight decay=0, batch=2 complete pieces, no gradient accumulation, seed=12345, no augmentation, peak LR=2e-4 and early diagnostic success after three checks with both accuracies above 99.5% and primary NLL below 0.04. Formal training independently initializes seed=42 and restores dropout/decay=0.1.', '',
 '| Objective | Initial NLL | Final NLL |','|---|---:|---:|']
 for key in ('t1','t2','t3'):text.append(f"| {key} | {r['initial_losses'][key]:.6f} | {r['final_losses'][key]:.6f} |")
 text+=['','![Measured training curves](examples/two-piece/loss_curves.png)','',
 '| Piece | Teacher-forced accuracy | Greedy continuation accuracy | Sampled continuation accuracy |','|---|---:|---:|---:|']
 for piece in r['pieces']:
  text.append(f"| {piece['piece']} | {100*piece['teacher_forced_accuracy']:.3f}% | {100*piece['outputs']['greedy']['continuation_token_accuracy']:.1f}% | {100*piece['outputs']['sampled']['continuation_token_accuracy']:.1f}% |")
 text+=['','Each prompt contains 64 BPE tokens; its reference continuation is the next 128. Both cached greedy generation and sampled generation (seed 42, temperature 0.8, top-k 20, top-p 0.9) reproduce all 128 reference tokens for both prompts. The pieces produce distinct continuations. All four full generated MIDIs decode with zero base-event grammar errors. The continuation-only 2/4/8-gram repetition ratios are all zero, matching these ground-truth excerpts; maximum identical-token run is one. Those excerpt statistics provide no evidence of a pathological loop, and are not a rule that legitimate musical repetition should be penalized. Ground-truth musical patterns can repeat elsewhere.', '',
 'Teacher-forced accuracy uses every valid next-token target in each complete piece, including EOS. Different initial contexts can impose unavoidable ambiguity after BOS. Existing deterministic tests verify exactly one shift and future-horizon PAD masks; all gradients were finite and clipped. This test proves the implementation can memorize and condition on two pieces. It does **not** prove generalization, final musical quality or long-horizon loop resistance.', '',
 'Standalone continuation MIDIs are clipped at the first new event onset, using the encoder-to-decoder tick scale. Full prompt-plus-continuation files are also provided to preserve metrical context. Original MIDI contains the source performance; the REMI reference retains the established tokenizer quantization/controller limitations.', '']
 for piece in r['pieces']:
  name=piece['piece'];meta=piece['metadata'];g=piece['outputs']['greedy']
  text +=[f"## Music {name}: {meta['composer']} — {meta['title']}",'',f"Official source: `{meta['source']}`; {meta['tokens']} BPE tokens, {meta['duration']:.2f} official musical seconds. Generated contextual excerpt: {g['notes']} notes, {g['pitch_diversity']} pitches, {g['duration_diversity']} note durations.",'',
   f"[Original](examples/two-piece/original_{name}.mid) · [Prompt](examples/two-piece/prompt_{name}.mid) · [Ground truth continuation](examples/two-piece/ground_truth_continuation_{name}.mid) · [Greedy continuation](examples/two-piece/generated_{name}_greedy_continuation.mid) · [Sampled continuation](examples/two-piece/generated_{name}_sampled_continuation.mid)",'',
   f"[Ground truth with prompt](examples/two-piece/ground_truth_full_{name}.mid) · [Greedy with prompt](examples/two-piece/generated_{name}_greedy_full.mid) · [Sampled with prompt](examples/two-piece/generated_{name}_sampled_full.mid)",'']
 text+=['No suitable synthesizer/SoundFont was installed, so no WAV/MP3 was rendered and no audio infrastructure was added. Open the MIDI files in your usual DAW or piano player. [Diagnostic configuration](examples/two-piece/smoke_config.yaml), [raw curves](examples/two-piece/loss_curves.csv), and `two-piece-smoke.json` contain the reproducible evidence. The large checkpoint is `runs/two-piece-final/smoke.pt`; it is excluded from Git and cannot be used by the formal pipeline resume command.']
 Path('docs/TWO_PIECE_SMOKE.md').write_text('\n'.join(text)+'\n')
 guide=f'''# Final training operator guide

Nothing in this preparation launched formal pretraining or a full QAT stage. The two-piece diagnostic passed; see [results and MIDI files](TWO_PIECE_SMOKE.md). Review/listen before running the launch command below.

## Fixed model and data

GPT-2 decoder, 12 layers, hidden 1024, 16 heads (64/head), context 2048, BPE vocabulary 4096. Primary parameters: **{b['parameters_primary']:,}**. With the two independent MTP heads: **{b['parameters_total']:,}** (+8,388,608). Primary loss predicts t+1; auxiliary losses predict t+2 and t+3 with weights 0.3 and 0.1. Deployment exports omit auxiliary heads and retain KV caching.

Persistent cache: `../midicreator-data/bpe/cache-4096`. Official train/validation/test counts are **11,219,280 / 1,273,824 / 1,450,851 tokens** (BOS/EOS included). Existing tokenizers, caches and official splits are reused. The launcher checks the tokenizer SHA-256, full manifest SHA-256 and every cached file SHA-256 against the saved inventory. It checks CUDA/BF16, quantization imports and 20 GiB free disk. No original dataset parsing or tokenization is needed. No new augmentation was introduced: pitch-changing BPE augmentation requires expansion/re-encoding; avoiding additional infrastructure keeps the frozen representation and readiness intact. Validation/test are never augmented; test is not used for checkpoint selection.

## Final hyperparameters and measurements

`configs/final-157m-mtp.yaml`: BF16 autocast with FP32 master/optimizer checkpoint state; AdamW; peak 2e-4, minimum 2e-5; weight decay/dropout 0.1; clip 1.0; SDPA; seed 42. Microbatch **2**, accumulation **9**, nominal 36,864 positions and **{b['tokens_per_step']:,.0f} measured valid input tokens per optimizer step**. One initial batch-4/accumulation-4 measurement exposed tail-padding loss of effective tokens; the final adjustment gets close to the requested 32,768 valid-token target. These were batch calibration measurements of one architecture, not architecture sweeps.

GB10 final calibration: **{b['tokens_per_second']:,.0f} non-padding tokens/s**, **{b['step_seconds']:.3f} s/optimizer step**, **{b['validation_seconds']:.2f} s/full validation**, **{b['peak_gpu_bytes']/2**30:.2f} GiB peak PyTorch GPU allocation**. Three timed optimizer steps followed two warmups. This is a short measurement, not sustained overnight thermal throughput. Raw evidence: `final-benchmark.json`; the initial batch calibration is separately preserved.

## 14-hour budget and stopping policy

The new window supersedes the earlier eight-hour setting. Default pretraining phase maximum **46,800 s (13 h)**; posttraining/QAT envelope **3,600 s (1 h)**; total maximum **50,400 s (14 h)**. Both are configurable at launch. At defaults, plan **{p['planned_optimizer_steps']:,} optimizer steps**, **{p['warmup_steps']} warmup steps (3%)**, then cosine decay to 2e-5. Expected capacity is **{p['estimated_input_tokens']:,} valid input tokens**, approximately {p['estimated_input_tokens']/11219280:.1f} training-cache passes. This is capacity, not an instruction to force that exposure after convergence.

The planner subtracts 180 s for final pretraining checkpoint/export and amortizes the measured full validation every 200 steps, estimated checkpoint I/O of 10 s/200 steps and estimated 15 s/MIDI sample every 400 steps. Formula: `floor((pre_seconds-180)/(measured_step_seconds + validation_seconds/200 + 10/200 + 15/400))`. Save/sample overhead values are conservative estimates, not measured claims. About {p['effective_step_seconds']:.3f} s/step including these allowances. The wall deadline remains authoritative if measured throughput changes. Do not promise that cosine reaches its floor if thermal slowdown forces an earlier wall stop.

Ordinary early stopping starts at 50M processed training tokens, patience five validations, minimum meaningful relative primary validation NLL improvement 0.5%. Auxiliary losses are logged separately. Save raw best-validation and latest complete states, plus three retained representative snapshots (hard links avoid duplicate periodic checkpoint writes). Best export is selected by validation primary NLL, never by test or sample repetition. Early convergence proceeds immediately to export/quantization; it does not wait out 13 hours. Numerical failures stop the pipeline and preserve stderr, diagnostic state and prior checkpoints.

The total deadline uses the original experiment start time, including downtime on resume. The pretraining trainer stops at optimizer boundaries with a 180 s save reserve. A parent watchdog signals overrunning subprocesses before their deadline and can kill them at the deadline, preserving prior atomic checkpoints. The posttraining hour includes reference export, PTQ, possible QAT, evaluation and final export; it is **not** an extra hour after these overheads. The parent reserves up to 600 s for finalization. Resume keeps the original schedule/budgets; it does not restart the clock or repeat completed quantization stages.

## Quantization readiness and actual QAT limitation

An isolated `.venv-quant` is installed; the training environment was not upgraded. OpenVINO 2026.5 / NNCF 3.5 / Optimum Intel 2.3 support verified group-128 symmetric INT4 PTQ and INT8 export, including cached CPU inference. The full **157M smoke model** produced a real INT4 IR artifact (85,686,280 bytes in the measured directory) and an INT8 reference. This is compressed OpenVINO inference, not a fake-quantized PyTorch model. Typical layers are INT4, while embeddings/backup weights remain INT8; no native Intel INT4 compute or speedup is promised. Measurement is on ARM64, not Surface.

**INT4 QAT is disabled in this prepared pipeline, using the explicitly permitted PTQ fallback.** NNCF group-wise FQ rejects this scheme. Native FQ-LoRA accepts compression/backward after a compatible rank and TorchAO dependency, but its stripped GPT-2 `c_attn` graph fails OpenVINO compilation with incompatible Transpose/Reshape shapes. `quantization-capabilities.json` records the actual exception. No one-hour QAT was launched and no QAT quality result is claimed. `configs/final-qat.yaml` retains LR 1e-5 and the one-hour cap for a future verified route. Further backend development is deferred as instructed.

The autonomous path preserves high precision, exports the best primary model, creates INT4 PTQ, optionally INT8, evaluates matched validation probes and writes the final INT4 deployment pointer. Its state records QAT as skipped and explains why. If a future backend passes the QAT capability flag, this launcher refuses to silently use an unreviewed runner. Today the posttraining hour is a maximum envelope; unused QAT time is not reassigned to pretraining.

`final-quantization-smoke.json` compares high precision/INT4/INT8 on the same small validation probes and prompts. These use deliberately overfit diagnostic weights. Any NLL change is a numerical comparison, not evidence that quantization improves or preserves final generalization. Sample decoding and musical-duration/wall-time factors are recorded. Surface measurements remain outstanding.

## Exact launch commands

The repository and both environments already exist on this machine. Check only (does not train):

```bash
cd /home/kalin_stas/Thesis_2026_12_02/ProjectA1
./scripts/train_full.sh --check
```

After reviewing the smoke results, launch the autonomous 14-hour-maximum pipeline:

```bash
cd /home/kalin_stas/Thesis_2026_12_02/ProjectA1
tmux new-session -d -s midi-final './scripts/train_full.sh --pretrain-seconds 46800 --qat-seconds 3600'
tmux attach-session -t midi-final
```

Detach with **Ctrl-b, then d**. Reconnect with `tmux attach-session -t midi-final`. Closing the browser, Codex or SSH does not stop tmux. No interactive stage approval, network model download or Codex temporary file is needed. The startup prints the unique experiment directory. Logs continue after the tmux session exits.

Monitor from another terminal:

```bash
cd /home/kalin_stas/Thesis_2026_12_02/ProjectA1
RUN=$(ls -dt ../midicreator-data/experiments/*/ | head -n 1)
./scripts/training_status.sh "$RUN"
tail -f "$RUN/pretraining.log"
# Alternatively inspect phase transitions:
tail -f "$RUN/pipeline.log"
```

Graceful operator stop (finishes the current optimizer boundary, saves and pauses; does not launch quantization):

```bash
./scripts/training_status.sh "$RUN" --stop
```

Resume that exact experiment inside a new tmux session:

```bash
cd /home/kalin_stas/Thesis_2026_12_02/ProjectA1
tmux new-session -d -s midi-resume "./scripts/resume_training.sh '$RUN'"
tmux attach-session -t midi-resume
```

Use the printed exact directory when multiple experiments exist; do not blindly select the latest unrelated run. PID ownership/start time is checked before signaling. File locks prevent two writers, and lock ownership is passed to children so killing a parent does not release an active child's ownership. `--resume` accepts only a directory with pipeline state, not the two-piece diagnostic checkpoint. A completed experiment returns without retraining.

## Output locations and reproduction

Formal runs: `../midicreator-data/experiments/<UTC timestamp>-<unique ID>/`:

- `pipeline.json`, `pipeline.log`, `budget.json`, `pretraining.yaml`, dataset/config/throughput snapshots and per-stage logs.
- `pretraining/best.pt`, `last.pt`, retained `step-N.pt`, metrics JSONL and periodic sample MIDI/SVG. Full state includes optimizer, scheduler, RNG, data cursor, early-stop state, token counters and elapsed time.
- `reference/`: selected best high-precision primary model plus bundled musical tokenizer.
- `int4_ptq/`, optional `int8_ptq/`: actual OpenVINO artifacts, matched probe evaluation and samples.
- `quantization-comparison.json`, `final.json`: quality deltas, explicit QAT fallback and final deployment locations.

Diagnostic outputs remain separate in `runs/two-piece-final/`; its large checkpoint/exports are ignored by Git. Small listening examples, loss curves and configuration are committed under `docs/examples/two-piece/`. No suitable synthesizer/SoundFont was installed; no audio files are supplied. Do not treat successful two-piece memorization as a quality baseline for a full-dataset model.

For a fresh checkout, follow README dataset/training environment instructions, then `./scripts/setup_quantization.sh` (binary wheels only; inherits pinned training packages through a local .pth file). The launch preflight verifies the saved cache content inventory and frozen BPE artifact. Full package evidence is in `quantization-environment-lock.txt`. The known PyTorch SM12.1 advertised-capability warning remains, despite successful BF16 execution. Long generation beyond the 2048-position window rebuilds a sliding context because GPT-2 uses absolute positions; the current short cached probes do not establish sustained real-time performance past that boundary.

## Portable Surface evaluation

Copy the chosen deployment directory and its musical tokenizer/cache manifest/prompts to the Surface. Install the pinned CPU inference dependencies there; the Linux venv/.pth file itself is not portable. The script accepts HF (`--backend pytorch`) or OpenVINO (`--backend openvino`) and does not assume a CUDA GPU.

```bash
python -m scripts.surface_benchmark --model PATH_TO_INT4_MODEL --cache PATH_TO_BPE_CACHE --output surface-results --backend openvino --tokens 128 --threads 4
```

Results include loading/compile time, RSS, weight size, time to first token, throughput and **decoded continuation musical seconds / wall generation seconds**. The principal real-time metric uses decoded duration, not merely the 19.50-token/s average density; the rough initial target is 39 tokens/s. Short probes do not bound burst latency. Use consistent prompts/seeds/thread counts and listen to outputs. Intel i7-1185G7/Iris Xe performance has not been measured here.
'''
 Path('docs/FINAL_TRAINING_GUIDE.md').write_text(guide)
 Path('docs/examples/two-piece/README.md').write_text('''# Listening artifacts and attribution

These are MAESTRO v3 training performances and diagnostic continuations. Source metadata and filenames are in ../../TWO_PIECE_SMOKE.md and ../../two-piece-smoke.json.

MAESTRO is provided by Google LLC under CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/ . Cite Curtis Hawthorne et al., Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset, ICLR 2019: https://openreview.net/forum?id=r1lYRjC9F7 . The original MIDI files are preserved as supplied; REMI references and generated/segmented files are derived diagnostic artifacts. No claim of musical originality or generalization is made.
''')
 print('Final guide and smoke report generated')


if __name__=='__main__':main()
