"""Download, verify and cache official MAESTRO MIDI only. Never fetch audio."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from collections import Counter
from pathlib import Path
import urllib.request
import zipfile
import numpy as np
from miditok import REMI
from .data import starts, validate_manifest

URL = 'https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip'
SHA256 = '70470ee253295c8d2c71e6d9d4a815189e35c89624b76d22fce5a019d5dde12c'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(root, cache, tokenizer_path, report):
    root, cache = Path(root), Path(cache)
    root.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    archive = root / 'maestro-v3.0.0-midi.zip'
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    if sha(archive) != SHA256:
        raise ValueError('Official archive checksum mismatch')
    if not (root / 'maestro-v3.0.0/maestro-v3.0.0.csv').exists():
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if not (root / name).resolve().is_relative_to(root.resolve()):
                    raise ValueError('Unsafe archive path')
            z.extractall(root)
    t = REMI(params=tokenizer_path)
    special = {s: t[s] for s in ('PAD_None', 'BOS_None', 'EOS_None', 'MASK_None')}
    fingerprint = hashlib.sha256((Path(tokenizer_path).read_text() + importlib.metadata.version('miditok') + importlib.metadata.version('symusic')).encode()).hexdigest()
    t.save(cache / 'tokenizer.json')
    (cache / 'vocabulary.json').write_text(json.dumps(t.vocab, indent=2))
    manifest = dict(dataset='MAESTRO', version='3.0.0', source=URL, archive_sha256=SHA256,
                    license='CC BY-NC-SA 4.0', tokenizer_fingerprint=fingerprint,
                    vocab_size=len(t), special_tokens=special, pieces=[], failures=[])
    freq = Counter()
    split_tokens = Counter()
    with (root / 'maestro-v3.0.0/maestro-v3.0.0.csv').open() as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows):
        source = root / 'maestro-v3.0.0' / row['midi_filename']
        try:
            file_sha = sha(source)
            name = hashlib.sha256((fingerprint + file_sha).encode()).hexdigest() + '.npy'
            dest = cache / name
            ids = None
            if dest.exists():
                try:
                    cached = np.load(dest, allow_pickle=False)
                    if cached.ndim == 1 and len(cached) >= 3 and cached[0] == special['BOS_None'] and cached[-1] == special['EOS_None'] and cached.min() >= 0 and cached.max() < len(t):
                        ids = cached
                except (ValueError, OSError, EOFError):
                    pass  # Recompute an interrupted or invalid cache entry.
            if ids is None:
                sequences = t(source)
                if len(sequences) != 1:
                    raise ValueError(f'Expected one piano stream, got {len(sequences)}')
                ids = np.asarray([special['BOS_None']] + sequences[0].ids + [special['EOS_None']], dtype=np.int32)
                if len(ids) < 3 or ids.min() < 0 or ids.max() >= len(t):
                    raise ValueError('Invalid token sequence')
                temporary = dest.with_suffix('.tmp')
                with temporary.open('wb') as f:
                    np.save(f, ids)
                os.replace(temporary, dest)
            freq.update(map(int, ids))
            split_tokens[row['split']] += len(ids)
            manifest['pieces'].append(dict(source=row['midi_filename'], sha256=file_sha, cache=name,
                split=row['split'], tokens=len(ids), duration=float(row['duration']),
                composer=row['canonical_composer'], title=row['canonical_title']))
        except Exception as e:
            manifest['failures'].append(dict(source=row['midi_filename'], reason=f'{type(e).__name__}: {e}'))
        if (i + 1) % 100 == 0:
            print(f'{i + 1}/{len(rows)}', flush=True)
    manifest['official_composition_overlaps'] = validate_manifest(manifest)
    (cache / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    lengths = [r['tokens'] for r in manifest['pieces']]
    duration = sum(r['duration'] for r in manifest['pieces'])
    stats = {k: v for k, v in manifest.items() if k != 'pieces'}
    stats.update(midi_files=len(rows), tokenized_files=len(lengths), failed_files=len(manifest['failures']),
        duration_seconds=duration, total_tokens=sum(lengths), split_tokens=dict(split_tokens),
        split_files=dict(Counter(r['split'] for r in manifest['pieces'])),
        length_quantiles=dict(zip(['min','p25','median','p75','p95','max'], map(float, np.percentile(lengths, [0,25,50,75,95,100])))),
        token_frequency={str(k): freq[k] for k in range(len(t))},
        special_token_counts={s: freq[i] for s, i in special.items()}, tokens_per_second=sum(lengths)/duration,
        training_windows={str(c): sum(len(starts(r['tokens'],c,c-1)) for r in manifest['pieces'] if r['split']=='train') for c in (256,512,1024)})
    report = Path(report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.with_suffix('.json').write_text(json.dumps(stats, indent=2))
    report.with_suffix('.md').write_text('# MAESTRO dataset reconstruction\n\n' +
        'Source: https://magenta.tensorflow.org/datasets/maestro — CC BY-NC-SA 4.0.\n\n' +
        'Official archive checksum verified; official piece splits retained; metadata composition overlaps listed below. No audio downloaded.\n\n' +
        '```json\n' + json.dumps({k:v for k,v in stats.items() if k not in ('token_frequency',)},indent=2) + '\n```\n\nFull frequency distribution: `DATASET_REPORT.json`. Tokens include BOS/EOS.\n\n' +
        'Dataset citation: Curtis Hawthorne et al., Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset, ICLR 2019. https://openreview.net/forum?id=r1lYRjC9F7 . License: https://creativecommons.org/licenses/by-nc-sa/4.0/ .\n')
    print(json.dumps({k:stats[k] for k in ('tokenized_files','failed_files','total_tokens','tokens_per_second')}))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--tokenizer', default='configs/tokenizer-v2.json')
    p.add_argument('--report', default='docs/DATASET_REPORT')
    a=p.parse_args()
    prepare(a.root,a.cache,a.tokenizer,a.report)
