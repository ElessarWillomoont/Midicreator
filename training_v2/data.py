"""Piece-local, memory-mapped windows with one shared boundary token."""
import bisect
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def starts(length, context, stride):
    if context < 2 or not 1 <= stride < context:
        raise ValueError('Require context >= 2 and 1 <= stride < context (boundary coverage)')
    return range(0, max(1, length - 1), stride)


class MusicDataset(Dataset):
    def __init__(self, cache, split, context=512, stride=None):
        self.root = Path(cache)
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        self.context, self.stride = context, context - 1 if stride is None else stride
        self.pieces = [r for r in self.manifest['pieces'] if r['split'] == split]
        self.ends = np.cumsum([len(starts(r['tokens'], context, self.stride)) for r in self.pieces]).tolist()
        self.pad = self.manifest['special_tokens']['PAD_None']
        self._arrays = {}

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        piece = bisect.bisect_right(self.ends, index)
        row = self.pieces[piece]
        offset = (index - (self.ends[piece - 1] if piece else 0)) * self.stride
        # Open on demand in each DataLoader process; no overlapping Python token lists.
        if row['cache'] not in self._arrays:
            self._arrays[row['cache']] = np.load(self.root / row['cache'], mmap_mode='r')
        tokens = self._arrays[row['cache']][offset:offset + self.context]
        x = torch.full((self.context,), self.pad, dtype=torch.long)
        x[:len(tokens)] = torch.tensor(tokens.astype(np.int64))
        mask = torch.arange(self.context) < len(tokens)
        labels = x.clone()
        labels[~mask] = -100
        return {'input_ids': x, 'attention_mask': mask.long(), 'labels': labels}


def validate_manifest(manifest):
    seen, compositions, overlaps = {}, {}, []
    for r in manifest['pieces']:
        for key in ('source', 'sha256'):
            value = (key, r[key])
            if value in seen:
                raise ValueError(f'Duplicate source/content: {r["source"]}')
            seen[value] = r['split']
        composition = (r['composer'], r['title'])
        if composition in compositions and compositions[composition] != r['split']:
            overlaps.append(dict(composer=composition[0], title=composition[1], splits=sorted({compositions[composition], r['split']})))
        compositions[composition] = r['split']
    return overlaps
