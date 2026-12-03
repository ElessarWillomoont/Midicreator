"""Bounded real-BPE integration checks: training, MTP, resume, export and MIDI."""
import json
from pathlib import Path
import torch
import yaml
from training_v2.train import train
from training_v2.data import MusicDataset
from training_v2.model import horizon_loss
from training_v2.tokenization import check_model_tokenizer
from miditok import REMI
from transformers import GPT2LMHeadModel


def main():
    report=json.loads(Path('docs/tokenizer-benchmark.json').read_text())
    results=[]
    for row in report['results'][1:]:
        size=row['vocab_size'];cache=row['cache']
        for mtp in (False,True):
            name=f'bpe-{size}-'+('mtp' if mtp else 'baseline')
            cfg=yaml.safe_load(Path('configs/tiny.yaml').read_text())
            cfg.update(cache=cache,output=f'runs/tokenizer-compatibility/{name}',device='cuda' if torch.cuda.is_available() else 'cpu',
                precision='bf16' if torch.cuda.is_available() else 'fp32',context=64,batch_size=16,accumulation=2,
                max_steps=3,eval_interval=3,checkpoint_interval=1,wall_seconds=90,sample_tokens=64,mtp_weights=[.3,.1] if mtp else [])
            Path(cfg['output']).mkdir(parents=True,exist_ok=False)
            train(cfg)
            saved=torch.load(Path(cfg['output'])/'last.pt',map_location='cpu',weights_only=False)
            logs=[json.loads(line) for line in (Path(cfg['output'])/'metrics.jsonl').read_text().splitlines()]
            # Independently compare primary loss with HF's internal single-shift loss.
            primary=GPT2LMHeadModel.from_pretrained(Path(cfg['output'])/'export').eval()
            t=REMI(params=Path(cache)/'tokenizer.json');dataset=MusicDataset(cache,'validation',64)
            check_model_tokenizer(primary,t,dataset.manifest)
            b={k:v.unsqueeze(0) for k,v in dataset[0].items()}
            with torch.no_grad():
                out=primary(**b,use_cache=False)
                explicit=horizon_loss(out.logits,b['labels'],1)
            assert torch.allclose(out.loss,explicit,atol=1e-6)
            assert not any('aux' in key for key in primary.state_dict())
            exact=None
            if mtp:
                resumed=cfg|{'output':cfg['output']+'-resumed'}
                train(resumed,str(Path(cfg['output'])/'step-1.pt'))
                back=torch.load(Path(resumed['output'])/'last.pt',map_location='cpu',weights_only=False)
                exact=all(torch.equal(value,back['model'][key]) for key,value in saved['model'].items())
                assert exact
            results.append(dict(name=name,config=cfg,steps=logs,exact_resume=exact,
                primary_hf_loss=float(out.loss),primary_explicit_loss=float(explicit),
                export_auxiliary_heads=False,tokenizer_bundled=(Path(cfg['output'])/'export/midi_tokenizer.json').exists()))
            if not logs[-1]['sample']['midi_decode_success']: raise ValueError('BPE sample failed to decode')
    # Full-state checkpoints cannot be reused with a different vocabulary/merge set.
    cfg=results[0]['config']|{'cache':report['results'][2]['cache'],'output':'runs/tokenizer-compatibility/rejected-mismatch'}
    try:
        train(cfg,str(Path(results[0]['config']['output'])/'step-1.pt'))
    except ValueError as error:
        mismatch=str(error)
        assert 'manifest changed' in mismatch.lower()
    else: raise AssertionError('Cross-tokenizer checkpoint was accepted')
    evidence=dict(results=results,cross_tokenizer_resume_rejection=mismatch,full_training_launched=False)
    Path('docs/tokenizer-compatibility.json').write_text(json.dumps(evidence,indent=2,allow_nan=False))
    print('All tokenizer compatibility checks passed',flush=True)


if __name__=='__main__': main()
