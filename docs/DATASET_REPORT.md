# MAESTRO dataset reconstruction

Source: https://magenta.tensorflow.org/datasets/maestro — CC BY-NC-SA 4.0.

Official archive checksum verified; official piece splits retained; metadata composition overlaps listed below. No audio downloaded.

```json
{
  "dataset": "MAESTRO",
  "version": "3.0.0",
  "source": "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip",
  "archive_sha256": "70470ee253295c8d2c71e6d9d4a815189e35c89624b76d22fce5a019d5dde12c",
  "license": "CC BY-NC-SA 4.0",
  "tokenizer_fingerprint": "fc5301956e973ceead836d235acd123270050b7ee7667477c8c8550873ebc0ae",
  "vocab_size": 465,
  "special_tokens": {
    "PAD_None": 0,
    "BOS_None": 1,
    "EOS_None": 2,
    "MASK_None": 3
  },
  "failures": [],
  "official_composition_overlaps": [
    {
      "composer": "Franz Schubert / Franz Liszt",
      "title": "Song Transcriptions: Aufenthalt, Gretchen am Spinnrade, Standchen von Shakespeare, Der Erlkonig",
      "splits": [
        "test",
        "train"
      ]
    },
    {
      "composer": "Franz Schubert / Franz Liszt",
      "title": "Song Transcriptions: Aufenthalt, Gretchen am Spinnrade, Standchen von Shakespeare, Der Erlkonig",
      "splits": [
        "test",
        "train"
      ]
    },
    {
      "composer": "Franz Schubert / Franz Liszt",
      "title": "Song Transcriptions: Aufenthalt, Gretchen am Spinnrade, Standchen von Shakespeare, Der Erlkonig",
      "splits": [
        "test",
        "train"
      ]
    },
    {
      "composer": "Joseph Haydn",
      "title": "Sonata in B-flat Major, Hob.XVI:41",
      "splits": [
        "train",
        "validation"
      ]
    },
    {
      "composer": "Joseph Haydn",
      "title": "Sonata in D Major, Hob. XVI:24",
      "splits": [
        "test",
        "validation"
      ]
    },
    {
      "composer": "Robert Schumann",
      "title": "Romances Op. 28, Nos. 2 and 3",
      "splits": [
        "test",
        "validation"
      ]
    },
    {
      "composer": "Wolfgang Amadeus Mozart",
      "title": "Sonata in F Major, K280",
      "splits": [
        "test",
        "train"
      ]
    }
  ],
  "midi_files": 1276,
  "tokenized_files": 1276,
  "failed_files": 0,
  "duration_seconds": 715151.5466480531,
  "total_tokens": 26669503,
  "split_tokens": {
    "train": 21449032,
    "validation": 2427329,
    "test": 2793142
  },
  "split_files": {
    "train": 962,
    "validation": 137,
    "test": 177
  },
  "length_quantiles": {
    "min": 547.0,
    "p25": 9086.25,
    "median": 16579.0,
    "p75": 27631.0,
    "p95": 58344.25,
    "max": 93006.0
  },
  "special_token_counts": {
    "PAD_None": 0,
    "BOS_None": 1276,
    "EOS_None": 1276,
    "MASK_None": 0
  },
  "tokens_per_second": 37.292100010132316,
  "training_windows": {
    "256": 84602,
    "512": 42448,
    "1024": 21461
  }
}
```

Full frequency distribution: `DATASET_REPORT.json`. Tokens include BOS/EOS.

Dataset citation: Curtis Hawthorne et al., Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset, ICLR 2019. https://openreview.net/forum?id=r1lYRjC9F7 . License: https://creativecommons.org/licenses/by-nc-sa/4.0/ .
