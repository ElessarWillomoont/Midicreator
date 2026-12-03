"""Pure budget/early-stop policy and single-writer run ownership."""
import contextlib,fcntl,json,math,os
from pathlib import Path


@contextlib.contextmanager
def exclusive(path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a+') as handle:
  try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise RuntimeError(f'Another process owns {path}')
  yield handle


def early_stop(state, loss, cfg):
 threshold=cfg.get('early_stopping_tokens')
 if threshold is None:return False
 best=state.get('early_best',float('inf'))
 if loss<best*(1-cfg.get('early_stopping_relative_improvement',.005)):
  state.update(early_best=loss,bad_validations=0)
 elif state['tokens']>=threshold:state['bad_validations']=state.get('bad_validations',0)+1
 if state['tokens']<threshold:state['bad_validations']=0
 return state.get('bad_validations',0)>=cfg.get('early_stopping_patience',5)


def plan(benchmark, pre_seconds=46800, post_seconds=3600):
 if pre_seconds<300 or post_seconds<300:raise ValueError('Budgets must each allow at least 300 seconds for safe completion')
 # Conservatively reserve save/export and amortize full validation, sampled MIDI and checkpoint I/O.
 reserve=180;checkpoint_seconds=10.;sample_seconds=15.
 effective=benchmark['step_seconds']+benchmark['validation_seconds']/200+checkpoint_seconds/200+sample_seconds/400
 steps=max(1,math.floor((pre_seconds-reserve)/effective))
 return dict(pretraining_seconds=pre_seconds,posttraining_seconds=post_seconds,total_seconds=pre_seconds+post_seconds,
  pretraining_save_export_reserve_seconds=reserve,posttraining_final_export_reserve_seconds=min(600,post_seconds*.2),
  checkpoint_seconds_estimate=checkpoint_seconds,sample_seconds_estimate=sample_seconds,
  effective_step_seconds=effective,planned_optimizer_steps=steps,warmup_steps=max(1,round(.03*steps)),
  estimated_input_tokens=round(steps*benchmark['tokens_per_step']),measured_step_seconds=benchmark['step_seconds'],
  measured_tokens_per_second=benchmark['tokens_per_second'],validation_seconds=benchmark['validation_seconds'],
  note='Short measured throughput; validation measured, save/sample overhead conservative estimates; hard deadline is authoritative')
