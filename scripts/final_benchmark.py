"""One fixed-architecture throughput calibration; never a model architecture sweep."""
import json,time
from pathlib import Path
import torch,yaml
from torch.utils.data import DataLoader
from training_v2.model import MusicModel
from training_v2.data import MusicDataset
from training_v2.train import seed_all,validate,autocast


def main():
 cfg=yaml.safe_load(Path('configs/final-157m-mtp.yaml').read_text());seed_all(42)
 cfg.update(vocab_size=4096)
 ds=MusicDataset(cfg['cache'],'train',2048)
 loader=iter(DataLoader(ds,batch_size=cfg['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(42)))
 model=MusicModel(cfg).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.1)
 measured=[];torch.cuda.reset_peak_memory_stats()
 for step in range(5):
  tick=time.perf_counter();opt.zero_grad(set_to_none=True);group=[next(loader) for _ in range(cfg['accumulation'])]
  counts={h:sum(int(b['labels'][:,h:].ne(-100).sum()) for b in group) for h in (1,2,3)};n=0
  for b in group:
   n+=int(b['attention_mask'].sum());b={k:v.cuda() for k,v in b.items()}
   with autocast(cfg,torch.device('cuda')):
    out=model(**b)
    loss=sum(out['losses'][f't{h}']*int(b['labels'][:,h:].ne(-100).sum())/counts[h]*w for h,w in ((1,1.),(2,.3),(3,.1)))
   loss.backward()
  norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();torch.cuda.synchronize()
  result=dict(step=step,seconds=time.perf_counter()-tick,tokens=n,losses={k:float(v.detach()) for k,v in out['losses'].items()},grad_norm=float(norm))
  if step>=2: measured.append(result)
  print(json.dumps(result),flush=True)
 val=MusicDataset(cfg['cache'],'validation',2048);vl=DataLoader(val,batch_size=cfg['batch_size'])
 tick=time.perf_counter();values=validate(model,vl,cfg,torch.device('cuda'));valtime=time.perf_counter()-tick
 result=dict(config=cfg,parameters_primary=sum(p.numel() for p in model.primary.parameters()),parameters_total=sum(p.numel() for p in model.parameters()),
  measured_steps=measured,step_seconds=sum(r['seconds'] for r in measured)/len(measured),tokens_per_step=sum(r['tokens'] for r in measured)/len(measured),
  tokens_per_second=sum(r['tokens'] for r in measured)/sum(r['seconds'] for r in measured),validation_seconds=valtime,validation_losses=values,
  peak_gpu_bytes=torch.cuda.max_memory_allocated(),cuda=torch.version.cuda,torch=torch.__version__,gpu=torch.cuda.get_device_name())
 Path('docs/final-benchmark.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
