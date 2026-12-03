"""Reproducible optimizer-step training, full-state resume and bounded runs."""
import argparse
import contextlib
import json
import math
import os
import random
import signal
import time
from pathlib import Path
import numpy as np
import psutil
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from .data import MusicDataset
from .model import MusicModel
from .control import early_stop, exclusive


def load_config():
    p=argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--set', action='append', default=[])
    p.add_argument('--resume')
    a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text())
    for arg in a.set:
        key,value=arg.split('=',1)
        cfg[key]=yaml.safe_load(value)
    return cfg,a.resume


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast(cfg, device):
    if cfg['precision']=='bf16':
        if device.type=='cuda' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 unsupported; use --set precision=fp32')
        return torch.autocast(device.type,dtype=torch.bfloat16)
    if cfg['precision']!='fp32':
        raise ValueError('Core pipeline supports fp32 or bf16')
    return contextlib.nullcontext()


def atomic_save(state, path):
    path=Path(path)
    torch.save(state,path.with_suffix('.tmp'))
    os.replace(path.with_suffix('.tmp'),path)


def checkpoint(model, optimizer, scheduler, state, cfg, fingerprint):
    return dict(model=model.state_dict(),optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
        state=state.copy(),config=cfg, fingerprint=fingerprint, rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        python_rng=random.getstate(), numpy_rng=np.random.get_state())


def restore_rng(saved):
    torch.set_rng_state(saved['rng']); random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(saved['cuda_rng'])


@torch.no_grad()
def validate(model, loader, cfg, device):
    was_training=model.training
    model.eval()
    totals,counts={},{}
    try:
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()}
            with autocast(cfg,device):
                out=model(**batch)
            for k,loss in out['losses'].items():
                h=int(k[1:]); n=batch['labels'][:,h:].ne(-100).sum().item()
                totals[k]=totals.get(k,0)+loss.item()*n
                counts[k]=counts.get(k,0)+n
        if not counts.get('t1',0):
            raise ValueError('Empty validation targets')
        return {k:totals[k]/counts[k] if counts[k] else 0. for k in totals}
    finally:
        model.train(was_training)


def scheduler_for(opt,cfg):
    steps=cfg['max_steps']
    warmup=cfg.get('warmup_steps',max(1,round(steps*cfg.get('warmup_fraction',0.02))))
    warmup=min(warmup,max(0,steps-1))
    floor=cfg['min_lr']/cfg['lr']
    def multiplier(step):
        if step<warmup:
            return (step+1)/max(1,warmup)
        fraction=min(1,(step-warmup)/max(1,steps-warmup))
        return floor+(1-floor)*0.5*(1+math.cos(math.pi*fraction))
    return torch.optim.lr_scheduler.LambdaLR(opt,multiplier)


def _train(cfg,resume=None):
    seed_all(cfg['seed'])
    device=torch.device(cfg.get('device','cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type=='cpu':
        torch.set_num_threads(cfg.get('cpu_threads',4))
    root=Path(cfg['output']); root.mkdir(parents=True,exist_ok=True)
    train_data=MusicDataset(cfg['cache'],'train',cfg['context'],cfg.get('stride'))
    val_data=MusicDataset(cfg['cache'],'validation',cfg['context'],cfg['context']-1)
    if not len(train_data) or not len(val_data):
        raise ValueError('Training and validation splits must be nonempty')
    manifest=train_data.manifest
    if manifest.get('tokenizer_model')=='BPE':
        from .tokenization import load_cache_tokenizer
        load_cache_tokenizer(cfg['cache'],manifest)
    cfg=cfg.copy()
    cfg.update(vocab_size=manifest['vocab_size'], pad_id=manifest['special_tokens']['PAD_None'],
        bos_id=manifest['special_tokens']['BOS_None'],eos_id=manifest['special_tokens']['EOS_None'])
    # Bind resume to the entire piece/split manifest, not only tokenizer configuration.
    import hashlib
    fingerprint=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    model=MusicModel(cfg).to(device)
    model.primary.config.midi_tokenizer_fingerprint=manifest['tokenizer_fingerprint'] if 'tokenizer_fingerprint' in manifest else fingerprint
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'],
        fused=bool(cfg.get('fused',False) and device.type=='cuda'))
    scheduler=scheduler_for(opt,cfg)
    state=dict(step=0,epoch=0,batch=0,tokens=0,elapsed=0.,best=float('inf'))
    if resume:
        saved=torch.load(resume,map_location='cpu',weights_only=False) # trusted local research checkpoints only
        if saved['fingerprint']!=fingerprint:
            raise ValueError('Dataset manifest changed since checkpoint')
        differences={k for k in cfg if cfg[k]!=saved['config'].get(k)} - {'output','wall_seconds','device','cpu_threads','workers','sample_tokens'}
        if differences:
            raise ValueError(f'Resume configuration changed: {sorted(differences)}')
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        state=saved['state']; restore_rng(saved)
    (root/'config.json').write_text(json.dumps(cfg,indent=2))
    loader_rng=torch.Generator().manual_seed(cfg['seed'])
    val_loader=DataLoader(val_data,batch_size=cfg['batch_size'],num_workers=cfg.get('workers',0),generator=loader_rng)
    stop=[False]
    old_handlers={s:signal.signal(s,lambda *_:stop.__setitem__(0,True)) for s in (signal.SIGINT,signal.SIGTERM)}
    started=time.monotonic(); prior_elapsed=state['elapsed']
    deadline=cfg['wall_seconds']-cfg.get('final_save_reserve_seconds',0)
    state['stop_reason']=None
    def save(name):
        state['elapsed']=prior_elapsed+time.monotonic()-started
        atomic_save(checkpoint(model,opt,scheduler,state,cfg,fingerprint),root/name)
    model.train()
    try:
        while state['step']<cfg['max_steps'] and not stop[0] and prior_elapsed+time.monotonic()-started<deadline:
            order=torch.randperm(len(train_data),generator=torch.Generator().manual_seed(cfg['seed']+state['epoch'])).tolist()
            offset=state['batch']*cfg['batch_size']
            loader=DataLoader(Subset(train_data,order[offset:]),batch_size=cfg['batch_size'],num_workers=cfg.get('workers',0),generator=loader_rng)
            it=iter(loader)
            while state['step']<cfg['max_steps']:
                batches=[]
                for _ in range(cfg['accumulation']):
                    try: batches.append(next(it))
                    except StopIteration: break
                if not batches: break
                tick=time.monotonic(); opt.zero_grad(set_to_none=True)
                horizons=range(1,len(model.weights)+2)
                counts={h:sum(b['labels'][:,h:].ne(-100).sum().item() for b in batches) for h in horizons}
                logs={f't{h}':0. for h in horizons}
                nonpad=0
                for batch in batches:
                    nonpad+=batch['attention_mask'].sum().item()
                    batch={k:v.to(device) for k,v in batch.items()}
                    with autocast(cfg,device):
                        out=model(**batch)
                        weighted=[]
                        for h in horizons:
                            n=batch['labels'][:,h:].ne(-100).sum().item()
                            loss=out['losses'][f't{h}']*n/max(1,counts[h])
                            logs[f't{h}']+=loss.item()
                            weighted.append(loss*(1. if h==1 else model.weights[h-2]))
                        loss=sum(weighted)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite training loss; incomplete step not committed')
                    loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'],error_if_nonfinite=True)
                lr=opt.param_groups[0]['lr']; opt.step(); scheduler.step()
                if device.type=='cuda': torch.cuda.synchronize()
                duration=time.monotonic()-tick
                state['step']+=1; state['batch']+=len(batches); state['tokens']+=nonpad
                row=dict(step=state['step'],train=logs,lr=lr,grad_norm=float(grad),tokens=state['tokens'],
                    tokens_per_second=nonpad/duration,step_seconds=duration,elapsed=prior_elapsed+time.monotonic()-started,
                    rss_bytes=psutil.Process().memory_info().rss,system_available_bytes=psutil.virtual_memory().available,
                    gpu_peak_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0)
                stopping_early=False
                if state['step']%cfg['eval_interval']==0 or state['step']==cfg['max_steps']:
                    values=validate(model,val_loader,cfg,device)
                    if not all(math.isfinite(v) for v in values.values()):
                        raise FloatingPointError('Non-finite validation loss')
                    row.update(validation=values,perplexity=math.exp(min(values['t1'],80)))
                    stopping_early=early_stop(state,values['t1'],cfg)
                    row['bad_validations']=state.get('bad_validations',0)
                    if values['t1']<state['best']:
                        state['best']=values['t1']; save('best.pt')
                if (state['step']%cfg.get('sample_interval',cfg['eval_interval'])==0 or state['step']==cfg['max_steps']) and prior_elapsed+time.monotonic()-started<deadline:
                    from .evaluate import sample_midi
                    rng=torch.get_rng_state(); cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []
                    try:
                        row['sample']=sample_midi(model.primary,manifest,cfg['cache'],root/f'sample-{state["step"]}.mid',cfg['seed'],cfg.get('sample_tokens',128))
                    finally:
                        torch.set_rng_state(rng)
                        if cuda_rng: torch.cuda.set_rng_state_all(cuda_rng)
                row['elapsed']=prior_elapsed+time.monotonic()-started
                with (root/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
                if state['step']%cfg['checkpoint_interval']==0:
                    save('last.pt')
                    snapshot=root/f'step-{state["step"]}.pt'
                    if snapshot.exists(): snapshot.unlink()
                    os.link(root/'last.pt',snapshot)
                    if cfg.get('checkpoint_keep'):
                        old=sorted(root.glob('step-*.pt'),key=lambda p:int(p.stem.split('-')[1]))[:-cfg['checkpoint_keep']]
                        for path in old:path.unlink()
                if stopping_early or stop[0] or prior_elapsed+time.monotonic()-started>=deadline:
                    state['stop_reason']='early_stopping' if stopping_early else 'signal' if stop[0] else 'budget'
                    stop[0]=True; break
            if not stop[0]: state['epoch']+=1; state['batch']=0
        state['stop_reason']=state.get('stop_reason') or ('steps' if state['step']>=cfg['max_steps'] else 'budget')
        save('last.pt')
        model.export(root/'export')
        import shutil
        if (Path(cfg['cache'])/'tokenizer.json').exists():
            shutil.copy2(Path(cfg['cache'])/'tokenizer.json',root/'export/midi_tokenizer.json')
    finally:
        # Interrupts stop only at completed optimizer boundaries; exceptions retain previous checkpoint.
        for s,handler in old_handlers.items(): signal.signal(s,handler)
    return state


def train(cfg,resume=None):
    with exclusive(Path(cfg['output'])/'.training.lock'):
        return _train(cfg,resume)


if __name__=='__main__':
    cfg,resume=load_config()
    train(cfg,resume)
