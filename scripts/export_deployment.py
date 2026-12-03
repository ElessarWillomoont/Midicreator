"""Native Intel weight compression with verified cached inference and validation probes."""
import argparse,json,shutil,time
from pathlib import Path
from optimum.intel import OVModelForCausalLM,OVWeightQuantizationConfig
from scripts.surface_benchmark import run

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--cache',required=True);p.add_argument('--bits',type=int,choices=(4,8),required=True);a=p.parse_args()
 root=Path(a.output)
 if root.exists():raise FileExistsError('Refuse to replace an existing deployment artifact')
 tick=time.perf_counter();quant=OVWeightQuantizationConfig(bits=a.bits,**({'group_size':128,'sym':True,'ratio':1.} if a.bits==4 else {}))
 model=OVModelForCausalLM.from_pretrained(a.model,export=True,compile=False,quantization_config=quant);model.save_pretrained(root)
 shutil.copy2(Path(a.cache)/'tokenizer.json',root/'midi_tokenizer.json')
 metrics=run(root,a.cache,root/'evaluation',count=64)
 metrics.update(bits=a.bits,group_size=128 if a.bits==4 else None,total_seconds=time.perf_counter()-tick,method='PTQ; not QAT',auxiliary_heads_exported=False)
 (root/'deployment.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics),flush=True)
