"""Portable native-BPE unit tests; no MAESTRO download or model training required."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from miditok import REMI, TokSequence
from symusic import Score, Track, Note, Tempo
from training_v2.tokenizer_benchmark import encode_cached, expansions, special_ids
from training_v2.tokenization import base_sequence, check_model_tokenizer
from training_v2.evaluate import decode_metrics
from training_v2.data import MusicDataset
from training_v2.model import MusicModel


@pytest.fixture
def bpe(tmp_path):
    score=Score(480); track=Track(name='piano',program=0,is_drum=False)
    track.notes.extend(Note(i*120,120,60+i%12,80) for i in range(128))
    score.tracks.append(track);score.tempos.append(Tempo(0,120))
    midi=tmp_path/'train.mid';score.dump_midi(midi)
    t=REMI(params='configs/tokenizer-v2.json');t.config.encode_ids_split='no'
    original=[1]+t.encode(midi,encode_ids=False)[0].ids+[2]
    t.train(vocab_size=512,model='BPE',files_paths=[midi],min_frequency=2)
    t.save(tmp_path/'tokenizer.json');t=REMI(params=tmp_path/'tokenizer.json')
    return t,original,tmp_path


def test_native_roundtrip_and_boundaries(bpe):
    t,original,root=bpe
    ids=encode_cached(t,original)
    assert len(ids)<len(original)
    assert special_ids(t)=={'PAD_None':0,'BOS_None':1,'EOS_None':2,'MASK_None':3}
    lengths=expansions(t)
    assert int(lengths[ids[1:-1]].sum())==len(original)-2
    assert base_sequence(t,ids).ids==original[1:-1]
    assert list(ids).count(1)==1 and list(ids).count(2)==1
    baseline=REMI(params='configs/tokenizer-v2.json')
    expected=baseline.decode([TokSequence(ids=original[1:-1])]).dumps_midi()
    assert t.decode([base_sequence(t,ids)]).dumps_midi()==expected
    metrics=decode_metrics(ids.tolist(),t,root/'roundtrip.mid')
    assert metrics['midi_decode_success'] and metrics['notes']==128
    assert metrics['token_error_ratio']==0


def test_low_numbered_learned_ids_are_explicitly_expanded(bpe):
    t,_,_=bpe
    # These IDs cannot be recognized as encoded via MidiTok's >=base-vocab heuristic.
    for i in (4,20,100):
        expected=TokSequence(ids=[i],are_ids_encoded=True)
        t.decode_token_ids(expected)
        assert base_sequence(t,[i]).ids==expected.ids
        assert not base_sequence(t,[i]).are_ids_encoded


def test_bpe_causal_mtp_and_padding(bpe):
    t,original,root=bpe
    ids=encode_cached(t,original)
    np.save(root/'piece.npy',ids)
    manifest=dict(vocab_size=len(t),special_tokens=special_ids(t),pieces=[dict(cache='piece.npy',tokens=len(ids),split='train')])
    (root/'manifest.json').write_text(json.dumps(manifest))
    data=MusicDataset(root,'train',32)
    batch={k:v.unsqueeze(0) for k,v in data[len(data)-1].items()}
    model=MusicModel(dict(vocab_size=len(t),context=32,hidden=32,layers=2,heads=2,dropout=0.,mtp_weights=[.3,.1])).eval()
    out=model(**batch)
    hf=model.primary(**batch,use_cache=False)
    assert torch.allclose(out['losses']['t1'],hf.loss,atol=1e-6)
    assert all(torch.isfinite(loss) for loss in out['losses'].values())
    out['loss'].backward()
    assert all(head.weight.grad is not None for head in model.aux)
    assert torch.equal(batch['input_ids'][batch['attention_mask'].bool()],batch['labels'][batch['attention_mask'].bool()])
    assert torch.all(batch['labels'][batch['attention_mask'].eq(0)]==-100)
    model.primary.config.eos_token_id=None
    from training_v2.evaluate import generate
    result,_=generate(model.primary,ids[:8].tolist(),40,seed=42)
    assert len(result)==40 and all(0<=i<len(t) and i not in (0,1,3) for i in result)


def test_tokenizer_identity_guard(bpe):
    t,_,root=bpe
    model=MusicModel(dict(vocab_size=len(t),context=32,hidden=32,layers=1,heads=2))
    fingerprint=hashlib.sha256((root/'tokenizer.json').read_bytes()).hexdigest()
    manifest=dict(vocab_size=len(t),tokenizer_fingerprint=fingerprint)
    with pytest.raises(ValueError,match='fingerprint'): check_model_tokenizer(model.primary,t,manifest)
    model.primary.config.midi_tokenizer_fingerprint=fingerprint
    check_model_tokenizer(model.primary,t,manifest)
    with pytest.raises(ValueError,match='fingerprints differ'):
        check_model_tokenizer(model.primary,t,manifest|{'tokenizer_fingerprint':'other'})
    model.export(root/'export')
    from transformers import GPT2LMHeadModel
    exported=GPT2LMHeadModel.from_pretrained(root/'export')
    check_model_tokenizer(exported,t,manifest)
    assert not any('aux' in name for name in exported.state_dict())


def test_cache_artifact_tampering_is_rejected(bpe):
    t,_,root=bpe
    from training_v2.tokenization import load_cache_tokenizer
    fingerprint=hashlib.sha256((root/'tokenizer.json').read_bytes()).hexdigest()
    load_cache_tokenizer(root,{'tokenizer_fingerprint':fingerprint})
    # Even a valid, same-sized tokenizer artifact must match its recorded bytes.
    with (root/'tokenizer.json').open('a') as f: f.write('\n')
    with pytest.raises(ValueError,match='file differs'):
        load_cache_tokenizer(root,{'tokenizer_fingerprint':fingerprint})


def test_coverage_rescales_encoder_ticks():
    from training_v2.tokenizer_benchmark import event_seconds
    from types import SimpleNamespace
    # Eight encoder ticks per quarter vs sixteen decoder ticks: two musical quarters.
    seq=SimpleNamespace(events=[SimpleNamespace(time=t) for t in (0,8,16)])
    decoded=SimpleNamespace(ticks_per_quarter=16,tempos=[SimpleNamespace(time=0,qpm=120)])
    assert np.allclose(event_seconds(seq,decoded,8),[0.,.5,1.])
