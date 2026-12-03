import json,time
from pathlib import Path
from types import SimpleNamespace
import pytest,yaml
from training_v2.control import early_stop,exclusive,plan


def test_early_stop_threshold_relative_improvement_and_resume():
 cfg=dict(early_stopping_tokens=50000000,early_stopping_patience=5,early_stopping_relative_improvement=.005)
 state=dict(tokens=49000000)
 for _ in range(8):assert not early_stop(state,2.,cfg)
 assert state['bad_validations']==0
 state['tokens']=50000000
 for _ in range(3):assert not early_stop(state,1.999,cfg)
 state=json.loads(json.dumps(state)) # checkpoint serialization preserves patience
 assert not early_stop(state,1.998,cfg)
 assert early_stop(state,1.997,cfg)
 assert not early_stop(state,1.98,cfg)
 assert state['bad_validations']==0


def test_budget_includes_overhead_and_warmup():
 b=dict(step_seconds=3.131849,tokens_per_step=33428.667,tokens_per_second=10673.78,validation_seconds=39.3191)
 p=plan(b)
 assert p['total_seconds']==50400 and p['pretraining_seconds']==46800
 assert p['planned_optimizer_steps']==13647 and p['warmup_steps']==409
 assert p['planned_optimizer_steps']*p['effective_step_seconds']+180<=46800
 q=plan(b,3600,600)
 assert q['planned_optimizer_steps']<p['planned_optimizer_steps']
 with pytest.raises(ValueError):plan(b,10,3600)


def test_single_writer(tmp_path):
 with exclusive(tmp_path/'lock'):
  with pytest.raises(RuntimeError):
   with exclusive(tmp_path/'lock'):pass


def test_resume_does_not_repeat_completed_training_or_int4(tmp_path,monkeypatch):
 import training_v2.pipeline as p
 root=tmp_path/'experiment';root.mkdir();cache=tmp_path/'cache';cache.mkdir()
 cfg=yaml.safe_load(Path('configs/final-157m-mtp.yaml').read_text());cfg['cache']=str(cache)
 (root/'pretraining.yaml').write_text(yaml.safe_dump(cfg))
 (root/'pretraining').mkdir();(root/'pretraining/best.pt').touch()
 (root/'reference').mkdir();(root/'reference/reference.json').write_text('{}')
 (root/'int4_ptq').mkdir();(root/'int4_ptq/deployment.json').write_text(json.dumps({'validation_probe_nll':2.1}))
 state=dict(created=time.time(),phase='int8_ptq',completed=['pretraining','reference_export','int4_ptq'],plan=plan(json.loads(Path('docs/final-benchmark.json').read_text())),post_started=time.time())
 (root/'pipeline.json').write_text(json.dumps(state))
 monkeypatch.setattr(p,'preflight',lambda:(cfg,{},dict(qat_decision='Unsupported test QAT path')))
 monkeypatch.setattr(p.signal,'signal',lambda *a:None)
 invoked=[]
 class Process:
  returncode=0
  def poll(self):return 0
 def fake(cmd,**kwargs):
  invoked.append(cmd)
  out=Path(cmd[cmd.index('--output')+1]);out.mkdir(parents=True,exist_ok=True)
  if 'scripts.export_deployment' in cmd:(out/'deployment.json').write_text(json.dumps({'validation_probe_nll':2.05}))
  else:(out/'benchmark.json').write_text(json.dumps({'validation_probe_nll':2.}))
  return Process()
 monkeypatch.setattr(p.subprocess,'Popen',fake)
 args=SimpleNamespace(check=False,resume=str(root),pretrain_seconds=46800,qat_seconds=3600)
 p.execute(args)
 assert len(invoked)==2 and all('training_v2.train' not in cmd for cmd in invoked)
 assert json.loads((root/'pipeline.json').read_text())['phase']=='complete'
 assert json.loads((root/'final.json').read_text())['qat']['status']=='skipped'
 p.execute(args)
 assert len(invoked)==2
