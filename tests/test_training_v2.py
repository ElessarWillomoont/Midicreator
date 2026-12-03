import json
from pathlib import Path
import numpy as np
import pytest
import torch
from miditok import REMI
from symusic import Score
from training_v2.data import MusicDataset, validate_manifest
from training_v2.model import MusicModel, horizon_loss
from training_v2.train import train, seed_all, validate
from training_v2.evaluate import generate, decode_metrics


def cfg(**kw):
    return dict(vocab_size=16,context=16,hidden=32,layers=2,heads=2,dropout=0.,mtp_weights=[.3,.1])|kw


@pytest.fixture
def cache(tmp_path):
    rows=[]
    for i,split in enumerate(['train','validation','test']):
        ids=np.array([1,4+i,7+i,10+i,2],dtype=np.int32)
        np.save(tmp_path/f'{i}.npy',ids)
        rows.append(dict(source=str(i),sha256=str(i),composer=str(i),title=str(i),split=split,tokens=5,cache=f'{i}.npy'))
    (tmp_path/'manifest.json').write_text(json.dumps(dict(pieces=rows,special_tokens={'PAD_None':0,'BOS_None':1,'EOS_None':2},vocab_size=16)))
    return tmp_path


@pytest.mark.parametrize('h',[1,2,3])
def test_target_alignment(h):
    labels=torch.tensor([[1,4,7,9,2,-100]])
    logits=torch.full((1,6,16),-30.)
    for t in range(6-h):
        if labels[0,t+h]!=-100: logits[0,t,labels[0,t+h]]=30.
    assert horizon_loss(logits,labels,h)<1e-6
    wrong=logits.roll(1,dims=-1)
    assert horizon_loss(wrong,labels,h)>10


def test_piece_boundary_eos_padding(cache):
    d=MusicDataset(cache,'train',4,3)
    assert len(d)==2
    assert d[0]['input_ids'].tolist()==[1,4,7,10]
    assert d[1]['input_ids'].tolist()==[10,2,0,0]
    assert d[1]['labels'].tolist()==[10,2,-100,-100]
    assert d[1]['attention_mask'].tolist()==[1,1,0,0]
    assert all(5 not in d[i]['input_ids'] for i in range(len(d)))
    manifest=d.manifest
    assert not validate_manifest(manifest)
    manifest['pieces'][1]['sha256']='0'
    with pytest.raises(ValueError): validate_manifest(manifest)


def test_causality_padding_hf_loss_backward():
    torch.manual_seed(3); m=MusicModel(cfg()).eval()
    x=torch.tensor([[1,4,7,9,2,0,0]])
    mask=x.ne(0).long(); labels=x.masked_fill(mask.eq(0),-100)
    out=m(x,mask,labels)
    hf=m.primary(x,attention_mask=mask,labels=labels)
    assert torch.allclose(out['losses']['t1'],hf.loss,atol=1e-6)
    changed=x.clone(); changed[0,3:]=8
    assert torch.allclose(out['logits'][:,:3],m(changed,mask)['logits'][:,:3],atol=1e-6)
    padding=out['logits'].clone(); padding[:,5:]=torch.randn_like(padding[:,5:])*100
    assert torch.allclose(horizon_loss(padding,labels,1),out['losses']['t1'])
    out['loss'].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert all(h.weight.grad.abs().sum()>0 for h in m.aux)


def test_kv_cache_and_generation():
    m=MusicModel(cfg()).eval(); x=torch.tensor([[1,4,7,9]])
    with torch.no_grad():
        full=m.primary(x).logits[:,-1]
        prefix=m.primary(x[:,:-1],use_cache=True)
        cached=m.primary(x[:,-1:],past_key_values=prefix.past_key_values,use_cache=True).logits[:,-1]
    assert torch.allclose(full,cached,atol=1e-5)
    a,_=generate(m.primary,[1,4],24,seed=12)
    b,_=generate(m.primary,[1,4],24,seed=12)
    assert a==b and 0 not in a and 1 not in a and 3 not in a


def test_round_trip(tmp_path):
    t=REMI(params='configs/tokenizer-v2.json')
    # Full genuine MIDI piece, not an empty fixture.
    source=next(Path('../midicreator-data/raw/maestro-v3.0.0').rglob('*.midi'),None)
    if source is None: pytest.skip('Official MIDI dataset not available')
    seq=t(source)
    original=list(seq[0].ids)
    decoded=t(seq); target=tmp_path/'roundtrip.mid'; decoded.dump_midi(target)
    reloaded=Score(target)
    assert sum(len(track.notes) for track in reloaded.tracks)>100
    again=t(target)
    assert original==again[0].ids
    metrics=decode_metrics([1]+original[:1000]+[2],t,tmp_path/'sample.mid')
    assert metrics['midi_decode_success'] and metrics['notes']>0
    assert metrics['token_error_ratio']==0


def test_overfit():
    seed_all(42); torch.set_num_threads(2)
    m=MusicModel(cfg(mtp_weights=[])); opt=torch.optim.AdamW(m.parameters(),lr=.01)
    x=torch.tensor([[1,4,7,9,2]]).repeat(4,1)
    initial=m(x,labels=x)['loss'].item()
    for _ in range(80):
        opt.zero_grad(); loss=m(x,labels=x)['loss']; loss.backward(); opt.step()
    final=m(x,labels=x)['loss'].item()
    assert final<.05 and final<initial*.05


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_bf16_gpu():
    m=MusicModel(cfg()).cuda(); x=torch.tensor([[1,4,7,9,2]],device='cuda')
    for _ in range(3):
        m.zero_grad()
        with torch.autocast('cuda',dtype=torch.bfloat16): out=m(x,labels=x)
        assert torch.isfinite(out['loss']); out['loss'].backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


def test_resume_exact(cache,tmp_path):
    config=cfg(dropout=.1,cache=str(cache),output=str(tmp_path/'full'),seed=42,batch_size=1,accumulation=1,lr=.003,min_lr=.0003,
        weight_decay=.1,precision='fp32',max_steps=4,wall_seconds=60,checkpoint_interval=2,eval_interval=99,
        workers=0,clip=1.,sample_tokens=8,device='cpu')
    # Skip generation: no tokenizer in this deterministic synthetic cache.
    import training_v2.evaluate as evaluation
    original=evaluation.sample_midi
    evaluation.sample_midi=lambda *a,**kw: {'fixture':True}
    try:
        train(config)
        saved=torch.load(tmp_path/'full/last.pt',weights_only=False)
        train(config|{'output':str(tmp_path/'resumed')},str(tmp_path/'full/step-2.pt'))
        resumed=torch.load(tmp_path/'resumed/last.pt',weights_only=False)
        assert saved['state']['tokens']==resumed['state']['tokens']
        assert saved['scheduler']==resumed['scheduler']
        for k in saved['model']: assert torch.equal(saved['model'][k],resumed['model'][k]),k
    finally: evaluation.sample_midi=original


def test_historical_vocabulary():
    tokenizer=REMI(params='configs/tokenizer-v2.json')
    assert tokenizer.vocab==json.loads(Path('shared/vocabulary/vocabulary.json').read_text())
    assert len(tokenizer)==465


def test_full_dataset_integrity():
    root=Path('../midicreator-data/cache')
    if not (root/'manifest.json').exists(): pytest.skip('Reconstructed cache not available')
    m=json.loads((root/'manifest.json').read_text())
    overlaps=validate_manifest(m)
    assert overlaps==m['official_composition_overlaps']
    assert len(m['pieces'])==1276 and not m['failures']
    for r in m['pieces']:
        a=np.load(root/r['cache'],mmap_mode='r')
        assert len(a)==r['tokens'] and a[0]==1 and a[-1]==2
        assert a.min()>=0 and a.max()<465
        assert np.count_nonzero(a==1)==1 and np.count_nonzero(a==2)==1
        assert not np.any(a==0)


def test_validation_restores_mode(cache):
    from torch.utils.data import DataLoader
    model=MusicModel(cfg())
    loader=DataLoader(MusicDataset(cache,'validation',16),batch_size=1)
    model.train()
    result=validate(model,loader,{'precision':'fp32'},torch.device('cpu'))
    assert model.training and set(result)=={'t1','t2','t3'}
    model.eval()
    validate(model,loader,{'precision':'fp32'},torch.device('cpu'))
    assert not model.training
