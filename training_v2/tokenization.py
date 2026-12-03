"""Explicit model-ID to REMI conversion for base and learned MidiTok vocabularies."""
import hashlib
from pathlib import Path
from miditok import REMI, TokSequence


def base_sequence(tokenizer, ids):
    """Expand BPE explicitly, including streams containing only low-numbered IDs.

    MidiTok's numeric-ID heuristic is ambiguous for such streams. All callers here
    pass IDs from the tokenizer's model vocabulary, never pre-expanded base IDs.
    """
    special = set(tokenizer.special_tokens_ids)
    seq = TokSequence(ids=[int(i) for i in ids if int(i) not in special],
                      are_ids_encoded=tokenizer.is_trained)
    if tokenizer.is_trained:
        tokenizer.decode_token_ids(seq)
    return seq


def check_model_tokenizer(model, tokenizer, manifest):
    if model.config.vocab_size != len(tokenizer) or len(tokenizer) != manifest['vocab_size']:
        raise ValueError('Model/cache/tokenizer vocabulary sizes differ')
    fingerprint = getattr(model.config, 'midi_tokenizer_fingerprint', None)
    if fingerprint is not None and fingerprint != manifest['tokenizer_fingerprint']:
        raise ValueError('Model and cache tokenizer fingerprints differ')
    if tokenizer.is_trained and fingerprint is None:
        raise ValueError('BPE models must carry a tokenizer fingerprint; export through training_v2')


def load_cache_tokenizer(cache, manifest):
    path=Path(cache)/'tokenizer.json'
    tokenizer=REMI(params=path)
    if tokenizer.is_trained:
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=manifest['tokenizer_fingerprint']:
            raise ValueError('BPE tokenizer file differs from its manifest fingerprint')
    return tokenizer
