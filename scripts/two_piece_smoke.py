"""Intentional two-piece memorization using the complete final 157M+MTP architecture."""
import argparse,hashlib,json,math,shutil,time
from pathlib import Path
import numpy as np
import torch,yaml
from miditok import REMI,TokSequence
from training_v2.model import MusicModel
from training_v2.train import seed_all,autocast,atomic_save
from training_v2.evaluate import generate,decode_metrics,repetition
from training_v2.tokenization import base_sequence


def greedy(model,prompt,count):
 was=model.training;model.eval();ids=list(prompt);past=None;result=[]
 with torch.no_grad():
  for _ in range(count):
   current=ids if past is None else [ids[-1]]
   out=model(torch.tensor([current],device='cuda'),past_key_values=past,use_cache=True)
   past=out.past_key_values;logits=out.logits[0,-1].clone();logits[[0,1,3]]=-float('inf')
   token=int(logits.argmax());ids.append(token);result.append(token)
   if token==2:break
 model.train(was);return result


def save_music(t,ids,path):
 score=t.decode([base_sequence(t,ids)]);score.dump_midi(path);return score


def suffix(score,boundary,path):
 # Clip on the same musical tick boundary, retaining tempo/meter context.
 result=score.clip(boundary,max(boundary+1,score.end()),clip_end=True).shift_time(-boundary)
 result.dump_midi(path)


def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=600);p.add_argument('--seconds',type=int,default=1200)
 p.add_argument('--output',default='runs/two-piece-final');a=p.parse_args()
 root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
 examples=Path('docs/examples/two-piece');examples.mkdir(parents=True,exist_ok=True)
 cfg=yaml.safe_load(Path('configs/final-157m-mtp.yaml').read_text());cfg.update(vocab_size=4096,dropout=0.,weight_decay=0.,seed=12345,output=a.output,max_steps=a.steps,wall_seconds=a.seconds,warmup_steps=15,batch_size=2,accumulation=1)
 cache=Path(cfg['cache']);m=json.loads((cache/'manifest.json').read_text());t=REMI(params=cache/'tokenizer.json')
 train=sorted([r for r in m['pieces'] if r['split']=='train'],key=lambda r:r['tokens'])
 rows=[train[0],next(r for r in train if r['composer']=='Edvard Grieg')]
 ids=[np.load(cache/r['cache']).tolist() for r in rows]
 # Full pieces are shorter than the architectural context; trim only shared right padding.
 length=max(map(len,ids));x=torch.zeros((2,length),dtype=torch.long,device='cuda');mask=torch.zeros_like(x)
 for i,seq in enumerate(ids):x[i,:len(seq)]=torch.tensor(seq,device='cuda');mask[i,:len(seq)]=1
 labels=x.masked_fill(mask.eq(0),-100)
 seed_all(cfg['seed']);model=MusicModel(cfg).cuda();model.primary.config.midi_tokenizer_fingerprint=m['tokenizer_fingerprint']
 opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=0.)
 schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1.,(s+1)/15)*(0.1+0.9*.5*(1+math.cos(math.pi*min(s,a.steps)/a.steps))))
 logs=[];started=time.monotonic();success=0
 @torch.no_grad()
 def evaluate():
  model.eval()
  with autocast(cfg,torch.device('cuda')):o=model(x,mask,labels)
  per=[]
  for i,seq in enumerate(ids):
   prediction=o['logits'][i,:len(seq)-1].argmax(-1)
   per.append(float(prediction.eq(x[i,1:len(seq)]).float().mean()))
  model.train();return {k:float(v) for k,v in o['losses'].items()},per
 initial,accuracy=evaluate()
 for step in range(1,a.steps+1):
  opt.zero_grad(set_to_none=True)
  with autocast(cfg,torch.device('cuda')):out=model(x,mask,labels)
  if not torch.isfinite(out['loss']):raise FloatingPointError('Nonfinite smoke loss')
  out['loss'].backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();schedule.step()
  if step%20==0 or step==1:
   losses,accuracy=evaluate();row=dict(step=step,losses=losses,accuracy=accuracy,grad_norm=float(norm),seconds=time.monotonic()-started)
   logs.append(row);print(json.dumps(row),flush=True)
   with (root/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   success=success+1 if min(accuracy)>.995 and losses['t1']<.04 else 0
   if success>=3:break
  if time.monotonic()-started>=a.seconds:break
 fit_seconds=time.monotonic()-started
 final,accuracy=evaluate();model.eval();results=[]
 for i,(r,seq) in enumerate(zip(rows,ids)):
  name='A' if i==0 else 'B';prompt=seq[:64];truth=seq[64:192]
  raw=Path('../midicreator-data/raw/maestro-v3.0.0')/r['source'];shutil.copy2(raw,examples/f'original_{name}.mid')
  prompt_score=save_music(t,prompt,examples/f'prompt_{name}.mid')
  from training_v2.tokenizer_benchmark import expansions
  from symusic import Score
  base=REMI(params='../midicreator-data/cache/tokenizer.json')
  processed=base.preprocess_score(Score(raw));events=base.encode(processed,encode_ids=False,no_preprocess_score=True)[0].events
  base_index=int(expansions(t)[np.asarray(prompt[1:])].sum())
  boundary=round(events[base_index].time*prompt_score.ticks_per_quarter/processed.ticks_per_quarter)
  save_music(t,seq,examples/f'remi_reference_{name}.mid')
  full_truth=save_music(t,prompt+truth,examples/f'ground_truth_full_{name}.mid');suffix(full_truth,boundary,examples/f'ground_truth_continuation_{name}.mid')
  outputs={}
  for method in ('greedy','sampled'):
   if method=='greedy':continuation=greedy(model.primary,prompt,len(truth));timing={}
   else:continuation,timing=generate(model.primary,prompt,len(truth),seed=42,temperature=.8,top_k=20,top_p=.9)
   full=save_music(t,prompt+continuation,examples/f'generated_{name}_{method}_full.mid')
   suffix(full,boundary,examples/f'generated_{name}_{method}_continuation.mid')
   metrics=decode_metrics(prompt+continuation,t,examples/f'generated_{name}_{method}_full.mid')
   same=sum(v==w for v,w in zip(continuation,truth))
   metrics.update(timing,generated_token_ids=continuation,continuation_token_accuracy=same/len(truth),generated_tokens=len(continuation),
    unique_tokens=len(set(continuation)),max_identical_run=max((len(list(g)) for _,g in __import__('itertools').groupby(continuation)),default=0),
    continuation_repeated_ngrams={str(n):repetition(continuation,n) for n in (2,4,8)},ground_truth_repeated_ngrams={str(n):repetition(truth,n) for n in (2,4,8)})
   outputs[method]=metrics
  with torch.no_grad():
   out=model(x,mask,labels);correct=float(torch.nn.functional.cross_entropy(out['logits'][i,:len(seq)-1].float(),x[i,1:len(seq)]))
  results.append(dict(piece=name,metadata=r,prompt_tokens=prompt,ground_truth_tokens=truth,teacher_forced_accuracy=accuracy[i],teacher_forced_nll=correct,outputs=outputs))
 # Different prompts must lead to the corresponding distinct continuations; scores remain descriptive.
 atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=schedule.state_dict(),config=cfg,step=step,
  note='DIAGNOSTIC TWO-PIECE ONLY; NEVER RESUME FORMAL TRAINING FROM THIS CHECKPOINT'),root/'smoke.pt')
 model.export(root/'export');shutil.copy2(cache/'tokenizer.json',root/'export/midi_tokenizer.json')
 evidence=dict(config=cfg,initial_losses=initial,final_losses=final,steps=step,training_seconds=fit_seconds,total_diagnostic_seconds=time.monotonic()-started,
  parameters_primary=sum(p.numel() for p in model.primary.parameters()),parameters_total=sum(p.numel() for p in model.parameters()),
  pieces=results,history=logs,augmentation=False,formal_training_launched=False,audio='No synthesizer/SoundFont available; no audio infrastructure installed')
 (root/'config.yaml').write_text(yaml.safe_dump(cfg));Path('docs/two-piece-smoke.json').write_text(json.dumps(evidence,indent=2))
 # Raw curves are portable; scripts.final_reports renders publication-style figures.
 import csv
 with (examples/'loss_curves.csv').open('w') as f:
  writer=csv.writer(f,lineterminator="\n");writer.writerow(['step','t1','t2','t3','accuracy_A','accuracy_B','grad_norm','seconds'])
  for row in logs:writer.writerow([row['step'],*[row['losses'][key] for key in ('t1','t2','t3')],*row['accuracy'],row['grad_norm'],row['seconds']])
 print('Smoke complete',initial,final,accuracy,flush=True)


if __name__=='__main__':main()
