"""Fixed-seed generation, MIDI validity and deployment timing evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import psutil
import torch
from miditok import REMI, TokSequence
from symusic import Score
from transformers import GPT2LMHeadModel
from .tokenization import base_sequence, check_model_tokenizer, load_cache_tokenizer


def repetition(ids,n):
    grams=[tuple(ids[i:i+n]) for i in range(len(ids)-n+1)]
    return 1-len(set(grams))/len(grams) if grams else 0.


@torch.no_grad()
def generate(model,prompt,count,seed=42,temperature=0.9,top_k=50,top_p=0.95):
    if not prompt or count<1 or temperature<=0 or not 0<top_p<=1 or top_k<0:
        raise ValueError('Require prompt, positive count/temperature, top_k>=0 and 0<top_p<=1')
    device=next(model.parameters()).device
    rng=torch.Generator(device=device).manual_seed(seed)
    was_training=model.training; model.eval()
    tokens=list(prompt); past=None; generated=[]; times=[]
    context=model.config.n_positions
    try:
        for _ in range(count):
            # GPT-2 absolute positions require a fresh window when the cache fills.
            if past is None or past.get_seq_length()>=context:
                past=None; current=tokens[-context:]
            else: current=[tokens[-1]]
            tick=time.perf_counter()
            out=model(torch.tensor([current],device=device),past_key_values=past,use_cache=True)
            past=out.past_key_values
            logits=out.logits[:,-1,:].float()/temperature
            logits[:,model.config.pad_token_id]=-float('inf')
            logits[:,model.config.bos_token_id]=-float('inf')
            logits[:,3]=-float('inf') # tokenizer contract: MASK_None
            if top_k:
                logits[logits<logits.topk(min(top_k,logits.size(-1))).values[:,-1:]]=-float('inf')
            values,indices=logits.sort(descending=True)
            remove=values.softmax(-1).cumsum(-1)>top_p
            remove[:,1:]=remove[:,:-1].clone(); remove[:,0]=False
            logits.scatter_(1,indices,values.masked_fill(remove,-float('inf')))
            token=int(torch.multinomial(logits.softmax(-1),1,generator=rng))
            if device.type=='cuda': torch.cuda.synchronize()
            times.append(time.perf_counter()-tick)
            tokens.append(token); generated.append(token)
            if token==model.config.eos_token_id: break
    finally: model.train(was_training)
    return generated,dict(time_to_first_token=times[0],generation_seconds=sum(times),tokens_per_second=len(times)/sum(times))


def decode_metrics(ids,tokenizer,path):
    sequence=[i for i in ids if i not in (0,1,2,3)]
    result=dict(repeated_ngrams={str(n):repetition(sequence,n) for n in (2,4,8)},
        token_range_valid=all(0<=i<len(tokenizer) for i in ids),midi_decode_success=False)
    try:
        expanded=base_sequence(tokenizer,sequence).ids
        result['base_repeated_ngrams']={str(n):repetition(expanded,n) for n in (2,4,8)}
        # Normalize grammar errors per base REMI event, independently of compression.
        result['token_error_ratio']=float(tokenizer.tokens_errors([TokSequence(ids=expanded)])[0])
        score=tokenizer.decode([TokSequence(ids=expanded)])
        score.dump_midi(path)
        reloaded=Score(path)
        notes=[n for t in reloaded.tracks for n in t.notes]
        result.update(midi_decode_success=True,notes=len(notes),pitch_diversity=len({n.pitch for n in notes}),
            duration_diversity=len({n.duration for n in notes}))
        if notes:
            duration=reloaded.to('second').end()
            result['musical_seconds']=float(duration)
            # Portable piano roll, with no plotting-library dependency.
            xmax=max(n.end for n in notes) or 1
            rects=''.join(f'<rect x="{n.time/xmax*1000:.2f}" y="{(108-n.pitch)*4}" width="{max(1,n.duration/xmax*1000):.2f}" height="3"/>' for n in notes)
            Path(path).with_suffix('.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 352"><g fill="#2563eb">{rects}</g></svg>')
    except Exception as e:
        result['decode_error']=f'{type(e).__name__}: {e}'
    return result


def sample_midi(model,manifest,cache,path,seed,count,prompt=None,temperature=.9,top_k=50,top_p=.95):
    import numpy as np
    t=load_cache_tokenizer(cache,manifest)
    check_model_tokenizer(model,t,manifest)
    if prompt is None:
        row=next(r for r in manifest['pieces'] if r['split']=='validation')
        prompt=np.load(Path(cache)/row['cache'])[:32].tolist()
    ids,timing=generate(model,prompt,count,seed,temperature,top_k,top_p)
    metrics=decode_metrics(prompt+ids,t,str(path))
    metrics.update(timing,generated_tokens=len(ids),prompt=prompt,seed=seed,temperature=temperature,top_k=top_k,top_p=top_p,
                   continuation_repetition={str(n):repetition(ids,n) for n in (2,4,8)})
    if metrics.get('musical_seconds'):
        try:
            prompt_score=t.decode([base_sequence(t,prompt)])
            prompt_duration=float(prompt_score.to('second').end())
            metrics['prompt_musical_seconds']=prompt_duration
            metrics['continuation_musical_seconds']=max(0.,metrics['musical_seconds']-prompt_duration)
            metrics['real_time_factor']=metrics['continuation_musical_seconds']/timing['generation_seconds']
        except Exception as e:
            metrics['duration_error']=str(e)
    return metrics


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True); p.add_argument('--cache',required=True)
    p.add_argument('--output',default='runs/evaluation/sample.mid'); p.add_argument('--tokens',type=int,default=128)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cpu')
    p.add_argument('--prompt-midi')
    p.add_argument('--loss-split',choices=['validation','test'])
    p.add_argument('--samples',type=int,default=1)
    p.add_argument('--temperature',type=float,default=.9)
    p.add_argument('--top-k',type=int,default=50)
    p.add_argument('--top-p',type=float,default=.95)
    a=p.parse_args(); torch.set_num_threads(4)
    tick=time.perf_counter(); model=GPT2LMHeadModel.from_pretrained(a.model).to(a.device)
    if a.device.startswith('cuda'): torch.cuda.synchronize()
    load=time.perf_counter()-tick
    manifest=json.loads((Path(a.cache)/'manifest.json').read_text())
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    prompt=None
    if a.prompt_midi:
        prompt=[manifest['special_tokens']['BOS_None']]+load_cache_tokenizer(a.cache,manifest)(a.prompt_midi)[0].ids
    if a.samples<1: p.error('--samples must be positive')
    import numpy as np
    rows=[r for r in manifest['pieces'] if r['split']=='validation']
    samples=[]
    for i in range(a.samples):
        output=Path(a.output) if a.samples==1 else Path(a.output).with_name(f'{Path(a.output).stem}-{i}.mid')
        chosen=prompt if prompt is not None else np.load(Path(a.cache)/rows[i%len(rows)]['cache'])[:32].tolist()
        samples.append(sample_midi(model,manifest,a.cache,output,a.seed+i,a.tokens,chosen,a.temperature,a.top_k,a.top_p))
    metrics=dict(samples=samples,midi_decode_success_rate=sum(s['midi_decode_success'] for s in samples)/len(samples),
        loading_seconds=load,rss_bytes=psutil.Process().memory_info().rss,
        model_bytes=sum(p.stat().st_size for p in Path(a.model).rglob('*') if p.is_file()))
    try:
        import resource
        metrics['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    except ImportError:
        metrics['peak_rss_bytes']=None
    if a.loss_split:
        from torch.utils.data import DataLoader
        from .data import MusicDataset
        from .model import horizon_loss
        import math
        dataset=MusicDataset(a.cache,a.loss_split,model.config.n_positions)
        total,count=0.,0
        model.eval()
        with torch.no_grad():
            for batch in DataLoader(dataset,batch_size=8):
                batch={k:v.to(a.device) for k,v in batch.items()}
                result=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False)
                n=int(batch['labels'][:,1:].ne(-100).sum())
                total+=float(horizon_loss(result.logits,batch['labels'],1))*n; count+=n
        metrics['primary_evaluation']=dict(split=a.loss_split,targets=count,loss=total/count,perplexity=math.exp(min(total/count,80)))
    Path(a.output).with_suffix('.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics))
