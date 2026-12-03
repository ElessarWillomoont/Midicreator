"""Select the best high-precision checkpoint and export only its primary HF model."""
import argparse,json,shutil,time,math
from pathlib import Path
import torch
from training_v2.model import MusicModel

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 tick=time.perf_counter();saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
 model=MusicModel(saved['config']);model.load_state_dict(saved['model'])
 m=json.loads((Path(saved['config']['cache'])/'manifest.json').read_text())
 model.primary.config.midi_tokenizer_fingerprint=m['tokenizer_fingerprint'];model.export(a.output)
 shutil.copy2(Path(saved['config']['cache'])/'tokenizer.json',Path(a.output)/'midi_tokenizer.json')
 (Path(a.output)/'reference.json').write_text(json.dumps(dict(checkpoint=str(Path(a.checkpoint).resolve()),step=saved['state']['step'],
  best_validation=saved['state']['best'] if math.isfinite(saved['state']['best']) else None,seconds=time.perf_counter()-tick,auxiliary_heads_exported=False),indent=2))
