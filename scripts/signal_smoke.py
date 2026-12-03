"""Verify SIGTERM saves a completed optimizer boundary, on a bounded CPU run."""
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import torch


def main():
    root=Path('runs/signal-smoke')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'metrics.jsonl').exists():
        raise RuntimeError('Use a clean runs/signal-smoke directory for reproducible evidence')
    command=[sys.executable,'-m','training_v2.train','--config','configs/tiny.yaml',
        '--set',f'output={root}','--set','device=cpu','--set','max_steps=10000',
        '--set','eval_interval=10000','--set','checkpoint_interval=250','--set','wall_seconds=60']
    with (root/'process.log').open('w') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+20
        while time.monotonic()<deadline and process.poll() is None:
            if (root/'metrics.jsonl').exists() and len((root/'metrics.jsonl').read_text().splitlines())>=2:
                process.terminate()
                break
            time.sleep(.01)
        else:
            process.terminate()
            process.wait(timeout=20)
            raise RuntimeError('Training did not reach two steps before signal test timeout')
        code=process.wait(timeout=20)
    saved=torch.load(root/'last.pt',map_location='cpu',weights_only=False)
    assert code==0 and 0<saved['state']['step']<10000
    assert (root/'export/config.json').exists()
    state=saved['state'].copy()
    if not math.isfinite(state['best']): state['best']=None
    evidence=dict(signal='SIGTERM',device='cpu',returncode=code,state=state,checkpoint_exists=True,primary_export_exists=True)
    Path('docs/signal-evidence.json').write_text(json.dumps(evidence,indent=2,allow_nan=False))
    print(json.dumps(evidence))


if __name__=='__main__': main()
