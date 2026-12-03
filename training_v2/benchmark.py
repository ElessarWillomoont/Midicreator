"""Short real-data GPU training benchmark; excludes first warmup steps."""
import argparse
import gc
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import platform
from pathlib import Path
import time
import psutil
import torch
import yaml
from torch.utils.data import DataLoader
from .data import MusicDataset
from .model import MusicModel
from .train import seed_all


def run(cache,contexts,batch,steps,fused,output,accumulation=1):
    if not torch.cuda.is_available(): raise RuntimeError('GPU benchmark requires CUDA')
    environment=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),machine=platform.machine(),
        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(),bf16=torch.cuda.is_bf16_supported(),
        packages={name:importlib.metadata.version(name) for name in ('transformers','miditok','symusic')},
        optional_libraries={name:importlib.util.find_spec(name) is not None for name in ('transformer_engine','torchao','bitsandbytes','openvino','onnxruntime')},
        system_memory=psutil.virtual_memory()._asdict(),gpu_free_total=torch.cuda.mem_get_info())
    results=[]
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    for arch in ('v1','v3-edge'):
        for context in contexts:
            for mtp in (False,True):
                seed_all(42); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                cfg=yaml.safe_load(Path(f'configs/{arch}.yaml').read_text())
                ds=MusicDataset(cache,'train',context)
                cfg.update(context=context,vocab_size=ds.manifest['vocab_size'],mtp_weights=[.3,.1] if mtp else [])
                model=MusicModel(cfg).cuda().train()
                opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],fused=fused)
                loader=iter(DataLoader(ds,batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(42)))
                elapsed=0.; tokens=0; losses=[]
                for i in range(steps+2):
                    tick=time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    group=[next(loader) for _ in range(accumulation)]
                    counts={h:sum(int(item['labels'][:,h:].ne(-100).sum()) for item in group) for h in range(1,len(model.weights)+2)}
                    nonpad=0
                    for item in group:
                        b={k:v.cuda() for k,v in item.items()}
                        nonpad+=int(b['attention_mask'].sum())
                        with torch.autocast('cuda',dtype=torch.bfloat16): out=model(**b)
                        if not torch.isfinite(out['loss']): raise FloatingPointError('Non-finite BF16 loss')
                        loss=sum(value*(1. if key=='t1' else model.weights[int(key[1:])-2])*int(b['labels'][:,int(key[1:]):].ne(-100).sum())/max(1,counts[int(key[1:])]) for key,value in out['losses'].items())
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
                    torch.cuda.synchronize()
                    losses.append({k:float(v) for k,v in out['losses'].items()})
                    if i>=2:
                        elapsed+=time.perf_counter()-tick; tokens+=nonpad
                rate=tokens/elapsed
                row=dict(architecture=arch,context=context,mtp=mtp,fused=fused,parameters=sum(p.numel() for p in model.parameters()),
                    batch_size=batch,effective_batch_size=batch*accumulation,accumulation=accumulation,measured_steps=steps,
                    tokens_per_second=rate,step_seconds=elapsed/steps,nonpadding_tokens=tokens,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),rss_bytes=psutil.Process().memory_info().rss,
                    available_system_bytes=psutil.virtual_memory().available,initial_loss=losses[0],final_loss=losses[-1],
                    estimated_tokens_by_hours={str(h):int(rate*h*3600) for h in (4,8,12)})
                results.append(row); print(json.dumps(row),flush=True)
                Path(output).write_text(json.dumps(dict(environment=environment,results=results),indent=2))
                del model,opt,out,loss,group,b,loader,ds; gc.collect()
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--cache',required=True)
    p.add_argument('--contexts',type=int,nargs='+',default=[256,512,1024]); p.add_argument('--batch',type=int,default=8)
    p.add_argument('--accumulation',type=int,default=1); p.add_argument('--steps',type=int,default=5); p.add_argument('--fused',action='store_true')
    p.add_argument('--output',default='docs/benchmark.json')
    a=p.parse_args(); run(a.cache,a.contexts,a.batch,a.steps,a.fused,a.output,a.accumulation)
