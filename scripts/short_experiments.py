"""Bounded GPU correctness evidence, not a musical quality experiment."""
import json
from pathlib import Path
import time
import torch
from training_v2.model import MusicModel
from training_v2.train import seed_all


def main():
    seed_all(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    cfg=dict(vocab_size=16,context=16,hidden=32,layers=2,heads=2,dropout=0.,mtp_weights=[.3,.1])
    model=MusicModel(cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    ids=torch.tensor([[1,4,7,9,2]],device=device).repeat(4,1)
    initial={k:float(v.detach()) for k,v in model(ids,labels=ids)['losses'].items()}
    tick=time.perf_counter()
    for _ in range(100):
        optimizer.zero_grad()
        with torch.autocast(device,dtype=torch.bfloat16): output=model(ids,labels=ids)
        output['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    final={k:float(v.detach()) for k,v in model(ids,labels=ids)['losses'].items()}
    assert final['t1']<.05
    evidence=dict(device=device,seed=42,precision='bf16 autocast',steps=100,initial=initial,final=final,
        seconds=time.perf_counter()-tick,description='Synthetic deterministic sequence overfit with MTP, no music-quality inference')
    Path('docs/overfit-evidence.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps(evidence))


if __name__=='__main__': main()
