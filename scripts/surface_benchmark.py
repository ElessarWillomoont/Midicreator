"""Portable HF/OpenVINO autoregressive benchmark; run on the actual Surface later."""
import argparse,json,platform,time
from pathlib import Path
import numpy as np
import torch
from miditok import REMI
from training_v2.evaluate import decode_metrics
from training_v2.tokenization import base_sequence


def run(model_path,cache,output,backend='openvino',count=128,seed=42,threads=4):
 torch.set_num_threads(threads);root=Path(output);root.mkdir(parents=True,exist_ok=True)
 tick=time.perf_counter()
 if backend=='openvino':
  from optimum.intel import OVModelForCausalLM
  model=OVModelForCausalLM.from_pretrained(model_path,compile=False,device='CPU',ov_config={'INFERENCE_NUM_THREADS':str(threads)});model.compile()
 else:
  from transformers import GPT2LMHeadModel
  model=GPT2LMHeadModel.from_pretrained(model_path).eval()
 load=time.perf_counter()-tick
 m=json.loads((Path(cache)/'manifest.json').read_text());t=REMI(params=Path(cache)/'tokenizer.json')
 if model.config.vocab_size!=m['vocab_size'] or getattr(model.config,'midi_tokenizer_fingerprint',None)!=m['tokenizer_fingerprint']:
  raise ValueError('Deployment tokenizer identity mismatch')
 rows=[r for r in m['pieces'] if r['split']=='validation'][:2];results=[];nll=0.;targets=0
 for i,row in enumerate(rows):
  seq=np.load(Path(cache)/row['cache']).tolist();prompt=seq[:64]
  # Fixed teacher-forced probes; these are validation samples, not full-set NLL.
  x=torch.tensor([seq[:128]])
  with torch.no_grad():out=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)
  logits=torch.as_tensor(out.logits).float();nll+=float(torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,4096),x[:,1:].reshape(-1),reduction='sum'));targets+=x.numel()-1
  ids=list(prompt);past=None;times=[];new=[];rng=torch.Generator().manual_seed(seed+i);cache_length=0
  for _ in range(count):
   if past is None or cache_length>=model.config.n_positions:past=None;current=ids[-model.config.n_positions:];cache_length=0
   else:current=[ids[-1]]
   tick=time.perf_counter()
   with torch.no_grad():out=model(input_ids=torch.tensor([current]),attention_mask=torch.ones((1,cache_length+len(current)),dtype=torch.long),past_key_values=past,use_cache=True)
   past=out.past_key_values;cache_length+=len(current)
   probs=torch.as_tensor(out.logits)[0,-1].float()/.9;probs[[0,1,3]]=-float('inf');probs[probs<probs.topk(50).values[-1]]=-float('inf')
   token=int(torch.multinomial(probs.softmax(-1),1,generator=rng));times.append(time.perf_counter()-tick);ids.append(token);new.append(token)
   if token==2:break
  metrics=decode_metrics(ids,t,root/f'sample-{i}.mid')
  prompt_seconds=float(t.decode([base_sequence(t,prompt)]).to('second').end())
  seconds=max(0.,metrics.get('musical_seconds',0)-prompt_seconds);wall=sum(times)
  metrics.update(seed=seed+i,prompt=prompt,generated_tokens=len(new),generation_seconds=wall,tokens_per_second=len(new)/wall,
   time_to_first_token=times[0],decoded_continuation_seconds=seconds,real_time_factor=seconds/wall)
  results.append(metrics)
 import psutil
 report=dict(backend=backend,platform=platform.platform(),processor=platform.processor(),threads=threads,loading_seconds=load,
  rss_bytes=psutil.Process().memory_info().rss,model_bytes=sum(p.stat().st_size for p in Path(model_path).rglob('*') if p.is_file()),
  sampling=dict(temperature=.9,top_k=50,top_p=1.),validation_probe_nll=nll/targets,validation_probe_targets=targets,samples=results,target_tokens_per_second=39.)
 (root/'benchmark.json').write_text(json.dumps(report,indent=2));return report


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--cache',required=True);p.add_argument('--output',required=True)
 p.add_argument('--backend',choices=['openvino','pytorch'],default='openvino');p.add_argument('--tokens',type=int,default=128);p.add_argument('--threads',type=int,default=4)
 a=p.parse_args();print(json.dumps(run(a.model,a.cache,a.output,a.backend,a.tokens,threads=a.threads)),flush=True)
