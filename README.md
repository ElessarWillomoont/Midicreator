
# Talk with piano

this is a project that bridges the gap between AI and music education by offering an interactive platform where learners can engage in a dialogue with a digital piano, fostering an intuitive understanding of music composition. Embracing the transformative power of AI, the project aims to democratize music learning, making it more accessible and enjoyable, particularly in under-resourced areas. While it stands on the frontier of educational innovation, the project is an ongoing exploration, seeking to refine the synergy between human musical creativity and machine intelligence.

## Before Use:

normaly, if you need to change the parameter of the program, only need to adjust the config.py

make sure to install packages or set up a virtual enviorment according to requirements.txt

due to the complexity to upload big file into github, if you want to generate melodis directly without training one yourself, you should following the step below:

    download the check point through the link below:
    
        https://drive.google.com/file/d/1v3GVClKDoLs4aSeJGOvs4v2jrSA1l2lS/view?usp=sharing
        
    put the ckpt_pretrained.pt into the folder shared/ckpt, there should be a file named here-should-have-ckpts.
    
The generator part is designed to interact with Yamaha Disklavier piano, if you use another deivce, you may need to adjust it based on your deivce

If you want to train the model yourself, feel free to adjust the parameter realated in config.py, but rember to adjust the PROJECT_NAME and ENTITY_NAME to your own wandb project, or if you don't want to use it, jus delete every line realated to wandb in model_train.py

## How to Use:

If you want to train a model yourself, first, prepare your own dataset(in form of midi file), and then, put all of your midi file in a folder in root folder of the project, and then, adjust the line below in the shared/configure.py, change maestro to the dataset folder of yourself.

    DATASET_LOC = "maestro" #folder of the dataset

Then, run pre_process/tokenlize_dataset.py, all of midifiles will be tokenlized into token ids, stored in the folder of dataset/dataset_json.

Then, run the pre_process/randomly_pick.py, the dataset will be splited into three part: train, validation, evaluation, you can adjust the ratio of the files through changing lines below in shared/configure.py

    PICK_RATIO = 0.1  # Ratio of files to pick for training/validation/evaluation

    SIZE_OF_TRAIN = 0.95  # Proportion of the dataset to use for training

    SIZE_OF_VAL = 0.04  # Proportion of the dataset to use for validation

    SIZE_OF_EVAL = 0.01  # Proportion of the dataset to use for evaluation

Then, run the model_training/model_training.py. the training process will begin.

feel free to adjust other prameters in shared/configure.py to fit your training device.

If you want just directly generate melodies, simply plug in the piano, and run the program_generating/generator.py
If the GUI doesn't work, adjust the following part in configure.py to suit the screen resouloution:

    # UI window dimensions
    WIDTH = 2880  # Window width of the monitor
    HEIGHT = 1680  # Window height of the monitor

Wish you a plesant journey!
    

## Training V2 research pipeline

The original implementation above is preserved as V0 at commit
`00b15701799ef54c7db4a3cb9d9f85f6e185a999`. Use the separate V2 package for new
training. Audit, experimental design and limitations: [docs/TRAINING_V2.md](docs/TRAINING_V2.md).
Dataset statistics: [docs/DATASET_REPORT.md](docs/DATASET_REPORT.md).
Measured hardware results: [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md).
Engineering evidence: [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md).

Python 3.12 environment used on DGX Spark (ARM64). No system packages or existing
GPU services need to be changed:

```bash
python3 -m venv .venv
source .venv/bin/activate
# GB10: install the official CUDA 13 ARM64 wheel first.
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-v2.txt
# On CPU-only hosts use the CPU wheel instead and precision=fp32.
```

The full MAESTRO v3 **MIDI-only** archive is 56 MB. The preparation command verifies
its official checksum, keeps official splits, saves cached REMI sequences, and
writes reports. Default storage is a sibling directory, outside Git. Set paths
explicitly if another location is preferred. The cache and raw MIDI are required
for the full integration tests. Unit tests can run without downloaded MIDI; those
integration tests skip when it is absent.

```bash
python -m training_v2.prepare --root ../midicreator-data/raw --cache ../midicreator-data/cache
python -m pytest -q tests/test_training_v2.py
python -m training_v2.benchmark --cache ../midicreator-data/cache --steps 10
python -m training_v2.benchmark --cache ../midicreator-data/cache --contexts 512 --batch 32 --accumulation 4 --steps 5 --fused --output docs/benchmark-fused.json
```

A short correctness run and primary-head export:

```bash
python -m training_v2.train --config configs/tiny.yaml --set device=cuda --set precision=bf16
# Resume the same experiment from a completed optimizer boundary:
python -m training_v2.train --config configs/tiny.yaml --set device=cuda --set precision=bf16 --resume runs/tiny/step-5.pt
python -m training_v2.evaluate --model runs/tiny/export --cache ../midicreator-data/cache --output runs/evaluation/sample.mid --seed 42 --tokens 128
# Alternatively use your own musical prompt:
python -m training_v2.evaluate --model runs/tiny/export --cache ../midicreator-data/cache --prompt-midi input.mid --output runs/evaluation/prompted.mid
```

Evaluation records n-gram repetition, token grammar errors, MIDI decode success,
pitch/duration diversity, loading/generation timings, memory, and a piano-roll SVG.
The default prompt is the first validation performance; use identical prompt MIDI,
seed, temperature/top-k/top-p defaults, and token count for model comparisons.
The real-time factor uses decoded duration added beyond the prompt. It is a
rough diagnostic; malformed events and tempo changes limit its interpretation.
Use `--samples 4` for a fixed set of validation prompts and a decoding-success
rate; add `--loss-split validation` for full next-token loss/perplexity. Reserve
`--loss-split test` for final evaluation after experimental choices are fixed.

Candidate full experiments are `configs/v1.yaml` (baseline), `configs/v2.yaml`
(same backbone/data plus MTP) and `configs/v3-edge.yaml` (512 hidden dimension).
Each defaults to a bounded 1,000-step pilot, not an approved overnight experiment.
Review the reports and select a matched token budget before a main run. The
following are reproducibility examples to use **after that review**, and were not
launched during this engineering phase:

```bash
python -m training_v2.train --config configs/v1.yaml --set max_steps=1000
python -m training_v2.train --config configs/v2.yaml --set max_steps=1000
python -m training_v2.train --config configs/v3-edge.yaml --set max_steps=1000
```

Export removes MTP auxiliary heads. Keep the saved cache tokenizer/vocabulary
with each deployed model; it represents musical events, not text. Optional Surface
PTQ tooling is provided but not executed or benchmarked on Intel hardware:

```bash
# Separate Surface-side environment:
pip install 'optimum-intel[openvino]'
python scripts/quantize_openvino.py --model runs/v3-edge/export --output runs/v3-edge/openvino-int8 --bits 8
python scripts/quantize_openvino.py --model runs/v3-edge/export --output runs/v3-edge/openvino-int4 --bits 4
```

Retain the high-precision model and compare converted outputs and primary
validation loss before considering QAT. No musical quality improvement, Intel
speedup, FP8 training acceleration or MTP benefit is claimed by this refactor.

The exact bounded real-data experiments reported in the thesis evidence can be
reproduced with `configs/smoke-baseline.yaml` and `configs/smoke-mtp.yaml` (20 GPU
steps each). Generate the diagnostic overfit evidence with
`python -m scripts.short_experiments`. Test graceful termination with
`python -m scripts.signal_smoke` in a clean `runs/signal-smoke` directory.
After reproducing all smoke runs, matched CPU evaluations, and the step-10
baseline resume, `python -m scripts.build_reports` regenerates the evidence
summary and benchmark report from the saved measurements.

## Optional REMI+BPE tokenizer experiments

The 465-ID REMI baseline remains unchanged. Native MidiTok BPE tokenizers with
1,024, 2,048 and 4,096 IDs are fitted only on the official MAESTRO training split;
learned artifacts and the source audit are in `tokenizer/bpe/`. See
[docs/TOKENIZER_BENCHMARK.md](docs/TOKENIZER_BENCHMARK.md) for compression,
measured context coverage, throughput, lossless baseline reconstruction,
vocabulary use and deployment estimates.

To analyze the committed BPE models on a freshly prepared baseline dataset:

```bash
python -m training_v2.tokenizer_benchmark --reuse-trained
python -m pytest -q tests/test_training_v2.py tests/test_bpe.py
python -m scripts.tokenizer_compatibility
python -m scripts.tokenizer_report
```

The benchmark refuses an existing output experiment directory. For another
analysis on this machine, choose a fresh `--output` directory and `--report` file.
To fit new native BPE models, omit `--reuse-trained` and choose a fresh
`--artifacts` directory as well. Provenance checks bind reused artifacts to the
same training corpus and base tokenizer. The original REMI cache is read only;
BPE caches use separate manifests and `.npy` files.

`configs/bpe-N-v1.yaml`, `configs/bpe-N-v2.yaml` and `configs/bpe-N-edge.yaml`
select each optional cache for the baseline, MTP and Edge architectures. These
full-model configurations have not been launched. Review the report and choose
matched musical exposure before training; equal BPE-token budgets cover different
amounts of music. Per-token perplexity is not directly comparable across vocabularies.

BPE checkpoints and exports require the exact matching tokenizer. Primary exports
now bundle `midi_tokenizer.json` and its fingerprint; the evaluation CLI rejects
mismatched vocabulary sizes or merge-set fingerprints and expands BPE explicitly
before MIDI decoding. Grammar-error metrics use base REMI events as their denominator.

## Final 157M + MTP autonomous run

The selected final architecture and the **14-hour maximum** operator workflow
are documented in [docs/FINAL_TRAINING_GUIDE.md](docs/FINAL_TRAINING_GUIDE.md).
The mandatory final-architecture two-piece test passed; listen to the
[originals, prompts and generated MIDI](docs/TWO_PIECE_SMOKE.md) before launching.

The prepared launcher uses 13 hours maximum BF16+MTP pretraining and a one-hour
posttraining envelope, configurable with `--pretrain-seconds` and `--qat-seconds`.
Early stopping can transition to quantization much sooner. **Native INT4 QAT export
failed the compatibility probe, so the authorized fallback is real OpenVINO INT4
PTQ, with high precision preserved and an optional INT8 reference.** No full
pretraining or full QAT stage was launched during preparation.

```bash
# Readiness checks only:
./scripts/train_full.sh --check
# Operator launch after reviewing the smoke results:
tmux new-session -d -s midi-final './scripts/train_full.sh --pretrain-seconds 46800 --qat-seconds 3600'
```

Use `scripts/training_status.sh RUN`, `scripts/training_status.sh RUN --stop`,
and `scripts/resume_training.sh RUN` to monitor, stop gracefully and restore the
same experiment. Full tmux commands, immutable resume budgets, output paths,
backend limitations and portable Surface benchmarking are in the guide.
