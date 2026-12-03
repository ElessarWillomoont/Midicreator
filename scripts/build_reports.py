"""Summarize measured JSON evidence without running any training."""
import json
from pathlib import Path
import torch


def main():
    root=Path('docs')
    full=torch.load('runs/smoke-baseline/last.pt',map_location='cpu',weights_only=False)
    resumed=torch.load('runs/smoke-resumed/last.pt',map_location='cpu',weights_only=False)
    identical=all(torch.equal(v,resumed['model'][k]) for k,v in full['model'].items())
    assert identical
    smoke={}
    for name in ('baseline','mtp','resumed'):
        run=Path(f'runs/smoke-{name}')
        rows=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
        cfg=json.loads((run/'config.json').read_text())
        smoke[name]=dict(config=cfg,initial_step=rows[0],final_step=rows[-1])
    smoke['gpu_resume_parameters_identical']=identical
    for name in ('baseline','mtp'):
        smoke[f'{name}_multi_prompt_evaluation']=json.loads(Path(f'runs/evaluation-{name}/sample.json').read_text())
    (root/'smoke-evidence.json').write_text(json.dumps(smoke,indent=2))
    for name in ('baseline','mtp'):
        (root/f'smoke-{name}-metrics.jsonl').write_text(Path(f'runs/smoke-{name}/metrics.jsonl').read_text())
    matrix=json.loads((root/'benchmark.json').read_text())
    large=json.loads((root/'benchmark-batch32.json').read_text())
    fused=json.loads((root/'benchmark-fused.json').read_text())
    # Assert data counts match baseline vs MTP for every final benchmark comparison.
    for group in (matrix,large,fused):
        for a,b in zip(group['results'][::2],group['results'][1::2]):
            assert a['nonpadding_tokens']==b['nonpadding_tokens']
    text='''# GB10 preliminary benchmark report

Measured on 2026-12-03. All values below are actual short-run measurements except the explicitly extrapolated capacity table. Full evidence: `benchmark.json`, `benchmark-batch32.json`, `benchmark-fused.json`, `smoke-evidence.json`, `overfit-evidence.json` and `test-results.txt`.

## Environment and protocol

NVIDIA GB10, ARM64, Python 3.12.3, PyTorch 2.9.1+cu130, CUDA runtime 13.0, driver 580.178.04, Transformers 4.57.3, MidiTok 3.0.6.post1, Symusic 0.6.0. BF16 autocast, FP32 master weights, SDPA, AdamW, clipping 1.0, no torch.compile. Optional FP8/quantization runtimes were absent. This wheel warns about SM12.1 being above its advertised 12.0 maximum; tested kernels nevertheless execute. GPU memory is unified; nvidia-smi cannot report a conventional per-device memory total. JSON records CUDA free/total memory, process RSS, available system memory and PyTorch allocation peaks. Existing inference services were left running, so results are not isolated-machine measurements.

Each benchmark starts from seed 42, draws matching shuffled real training windows from a dedicated generator, uses two unmeasured warmup optimizer steps, and synchronizes CUDA around timing. Baseline/MTP use identical input tokens. Time includes data fetching, transfer, forward/backward, clipping and optimizer update. A 10-step timed context matrix uses batch 8, accumulation 1. The five-step candidate-batch and fused comparisons use batch 32, accumulation 4 (effective batch 128). Nonpadding tokens include boundary tokens; primary-target counts are slightly smaller. Memory peaks include warmup and the runtime/optimizer footprint. Initial/final losses are the last microbatch in the first/final optimizer step, on different data, not heldout test losses or quality evidence.

## Context and architecture matrix

| Model | Context | MTP | Parameters | Tokens/s | Step s | GPU allocated peak GiB | Initial/final t1 loss |
|---|---:|:---:|---:|---:|---:|---:|---:|
'''
    for r in matrix['results']:
        text+=f"| {r['architecture']} | {r['context']} | {r['mtp']} | {r['parameters']:,} | {r['tokens_per_second']:,.0f} | {r['step_seconds']:.4f} | {r['peak_gpu_bytes']/2**30:.2f} | {r['initial_loss']['t1']:.4f} / {r['final_loss']['t1']:.4f} |\n"
    text+='''
## Candidate effective batch and optimizer comparison

Context 512, microbatch 32, accumulation 4, effective batch 128:

| Model | MTP | Unfused tokens/s | Fused tokens/s | Unfused step s | Unfused GPU peak GiB |
|---|:---:|---:|---:|---:|---:|
'''
    for a,b in zip(large['results'],fused['results']):
        text+=f"| {a['architecture']} | {a['mtp']} | {a['tokens_per_second']:,.0f} | {b['tokens_per_second']:,.0f} | {a['step_seconds']:.3f} | {a['peak_gpu_bytes']/2**30:.2f} |\n"
    text+='''
Differences in fused/nonfused timing are small relative to this short protocol. Keep fused=False by default; no reliable acceleration claim is made. MTP adds 714,240 parameters to Standard and 476,160 to Edge, and modest training overhead here. It adds no parameters to the exported primary model. Context-512 baseline sizes are 43,279,104 and 19,415,552 parameters respectively. Their FP32 weight payloads are approximately 165.1 and 74.1 MiB before format overhead; these are arithmetic sizes, not measured quantized artifacts. Actual serialized tiny export size is in smoke evidence.

## Estimated capacity, not sustained measurements

The following extrapolates the unfused effective-batch-128 rates with no validation/checkpoint/thermal overhead. Parentheses reserve an illustrative 20% for overhead/contention. The reserve is an assumption, not a measured duty cycle. Neither table is a recommendation to train for that many tokens.

| Model | MTP | 4h million tokens (80%) | 8h million tokens (80%) | 12h million tokens (80%) |
|---|:---:|---:|---:|---:|
'''
    for r in large['results']:
        cells=[f'{r["tokens_per_second"]*h*3600/1e6:,.1f} ({r["tokens_per_second"]*h*3600*.8/1e6:,.1f})' for h in (4,8,12)]
        text+=f"| {r['architecture']} | {r['mtp']} | "+' | '.join(cells)+' |\n'
    text+='''
Training has only 21.449M unique cached tokens. Four-hour throughput capacity therefore represents many passes; blindly filling an overnight budget could overfit. Validation/checkpoint cost and sustained thermals require a longer pilot to refine these estimates. Surface inference speed cannot be inferred from these GPU training rates. Dataset density is 37.2921 tokens/musical second on average, with pieces of variable density.

## Correctness and bounded training evidence

The deterministic synthetic MTP overfit experiment ran 100 BF16 GPU steps. Primary loss fell from '''
    overfit=json.loads((root/'overfit-evidence.json').read_text())
    text+=f"{overfit['initial']['t1']:.6f} to {overfit['final']['t1']:.6f}; t2/t3 final losses were {overfit['final']['t2']:.6f}/{overfit['final']['t3']:.6f}. This checks optimization and target learnability, not musical quality.\n\n"
    text+='''Tiny real-MAESTRO smoke runs use 2 layers, 64 hidden, 2 heads, context 64, microbatch 32, accumulation 2, BF16 and 20 steps. Both processed exactly 81,806 nonpadding tokens, use the same split/order, and finish a full official validation pass. Full logs and configuration are retained.

| Tiny run | First training t1 | Final training t1 | Full validation t1 | Primary perplexity | MIDI sample parses |
|---|---:|---:|---:|---:|:---:|
'''
    for name in ('baseline','mtp'):
        first=smoke[name]['initial_step'];last=smoke[name]['final_step']
        text+=f"| {name} | {first['train']['t1']:.4f} | {last['train']['t1']:.4f} | {last['validation']['t1']:.4f} | {last['perplexity']:.2f} | {last['sample']['midi_decode_success']} |\n"
    text+='''
Resuming the GPU baseline from step 10 produced bit-identical final parameters to the uninterrupted 20-step run, with matching final validation loss. The unit test separately verifies exact CPU resume with dropout enabled. Test output records the full pass count and the CUDA capability warning. Tests cover token round-trip, full-cache integrity, target alignment for all horizons, EOS/PAD boundaries, causal attention, validation mode restoration, gradients, overfitting, BF16, caching and deterministic generation.

Four matched validation prompts and seeds 42–45 were evaluated per tiny export on the ARM64 CPU. Full timing, loading, process peak memory, token errors, repetition, pitch/duration diversity and decoder results are in smoke-evidence.json. These are tiny-model diagnostics, not Surface or final-model deployment measurements. Some grammatically incorrect generated tokens are tolerated by the decoder. File parse success does not establish a good musical continuation.

No heldout test loss was measured during tuning; the test split remains reserved for final evaluation. No trained Standard/Edge sample quality or Intel quantization performance is available. The evaluation CLI can compute full primary validation/test loss and multiple matched MIDI prompts for later experiments.

## Proposed settings for review

Start with the configured V1/V2 matched 1,000-step pilot (~65M input tokens, roughly three passes), not an entire overnight allocation. Use context 512, stride 511, batch 32, accumulation 4, AdamW at 3e-4 down to 3e-5, weight decay 0.1, clipping 1.0, BF16, SDPA, dropout 0.1 and seed 42. Warmup is 20 optimizer steps (2% of this token budget, approximately 1.3M input tokens); cosine duration is derived from the same 1,000-step budget. Evaluate/checkpoint every 250 steps, preserve the best primary validation loss and use a soft four-hour safety cap. Expected training-only duration from this short benchmark is approximately half an hour for Standard; evaluation/checkpoint and thermal overhead extend it. No such pilot has been launched.

Keep V2 identical except for weights [0.3, 0.1]. Compare at equal processed tokens, not different wall-clock cutoffs. V3 uses hidden 512/8 heads with the same data/objective and 19.4M primary parameters. Assess the pilot's validation trajectory and samples before increasing the token budget or changing regularization. A longer overnight budget must be recalculated from measured sustained throughput and selected token exposure; it is not prescribed by available wall time. Review official metadata overlaps before making composition-disjoint evaluation claims.
'''
    (root/'BENCHMARK_REPORT.md').write_text(text)


if __name__=='__main__': main()
