"""Autonomous, deadline-aware training and verified Intel PTQ fallback orchestration."""
import argparse,hashlib,json,os,signal,subprocess,sys,time,traceback,uuid
from pathlib import Path
import numpy as np
import psutil,torch,yaml
from .control import exclusive,plan
from .tokenization import load_cache_tokenizer
from .tokenizer_benchmark import atomic_json

REPO=Path(__file__).resolve().parents[1]
PYTHON=REPO/'.venv/bin/python'
QUANT=REPO/'.venv-quant/bin/python'


def preflight():
 cfg=yaml.safe_load((REPO/'configs/final-157m-mtp.yaml').read_text())
 smoke=json.loads((REPO/'docs/two-piece-smoke.json').read_text())
 if any(cfg[key]!=smoke['config'][key] for key in ('layers','hidden','heads','context','mtp_weights')):raise RuntimeError('Mandatory smoke architecture differs from final configuration')
 if smoke['final_losses']['t1']>=.1*smoke['initial_losses']['t1'] or min(piece['teacher_forced_accuracy'] for piece in smoke['pieces'])<.99:raise RuntimeError('Mandatory two-piece smoke did not pass')
 if any(not value['midi_decode_success'] for piece in smoke['pieces'] for value in piece['outputs'].values()):raise RuntimeError('Mandatory smoke MIDI decoding failed')
 cache=Path(cfg['cache']).resolve();m=json.loads((cache/'manifest.json').read_text());t=load_cache_tokenizer(cache,m)
 expected=json.loads((REPO/'tokenizer/bpe/provenance.json').read_text())['4096']['tokenizer_sha256']
 if m['tokenizer_fingerprint']!=expected or len(t)!=4096:raise ValueError('Final tokenizer fingerprint differs')
 if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
 inventory=json.loads((REPO/'docs/final-dataset-inventory.json').read_text())
 if hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest()!=inventory['manifest_sha256']:raise ValueError('Dataset manifest fingerprint changed')
 from .data import validate_manifest
 validate_manifest(m)
 for r in m['pieces']:
  if hashlib.sha256((cache/r['cache']).read_bytes()).hexdigest()!=inventory['files'][r['cache']]:raise ValueError('Token cache content fingerprint changed')
  x=np.load(cache/r['cache'],mmap_mode='r')
  if len(x)!=r['tokens'] or x[0]!=1 or x[-1]!=2 or x.min()<0 or x.max()>=4096:raise ValueError(f'Corrupt cache {r["source"]}')
 if __import__('shutil').disk_usage(REPO).free<20*2**30:raise RuntimeError('Reserve at least 20 GiB free disk for checkpoints/exports')
 if not QUANT.exists():raise RuntimeError('Quantization environment .venv-quant is missing; see setup script')
 cap=json.loads((REPO/'docs/quantization-capabilities.json').read_text())
 if not cap['ptq']['4']['success']:raise RuntimeError('No verified INT4 export capability')
 # This prepared pipeline intentionally selects the documented supported PTQ fallback.
 if cap['qat_supported']:raise RuntimeError('QAT backend changed; review and implement the validated runner before use')
 subprocess.run([str(QUANT),'-c','from optimum.intel import OVModelForCausalLM; import nncf,openvino'],check=True)
 cfg['cache']=str(cache)
 return cfg,m,cap


def status(root,stop=False):
 root=Path(root).resolve();state=json.loads((root/'pipeline.json').read_text())
 print(json.dumps(state,indent=2))
 if stop:
  proc=psutil.Process(state['pid'])
  if abs(proc.create_time()-state['pid_birth'])>.1 or proc.uids().real!=os.getuid() or 'training_v2.pipeline' not in ' '.join(proc.cmdline()):
   raise RuntimeError('PID ownership/start-time mismatch; refusing to signal')
  proc.send_signal(signal.SIGTERM);print('Graceful stop requested')


def execute(args):
 if args.resume and (Path(args.resume)/'pipeline.json').exists():
  previous=json.loads((Path(args.resume)/'pipeline.json').read_text())
  if previous['phase']=='complete':print('Already complete:',Path(args.resume).resolve());return
 invoked=time.time();cfg,m,cap=preflight();benchmark=json.loads((REPO/'docs/final-benchmark.json').read_text())
 if args.check:
  print(json.dumps(dict(preflight='passed',plan=plan(benchmark,args.pretrain_seconds,args.qat_seconds),
   qat='unsupported route: verified INT4 PTQ fallback',split_tokens={s:sum(r['tokens'] for r in m['pieces'] if r['split']==s) for s in ('train','validation','test')}),indent=2));return
 if args.resume:
  root=Path(args.resume).resolve()
  if not (root/'pipeline.json').exists():raise ValueError('Not a pipeline experiment directory')
 else:
  root=Path(args.output_base).resolve()/(time.strftime('%Y%m%d-%H%M%S',time.gmtime())+'-'+uuid.uuid4().hex[:6]);root.mkdir(parents=True,exist_ok=False)
 with exclusive(root/'.pipeline.lock') as owner:
  state=json.loads((root/'pipeline.json').read_text()) if args.resume else dict(created=invoked,phase='created',completed=[],plan=plan(benchmark,args.pretrain_seconds,args.qat_seconds))
  if state['phase']=='complete':print('Already complete:',root);return
  if args.resume and (args.pretrain_seconds!=state['plan']['pretraining_seconds'] or args.qat_seconds!=state['plan']['posttraining_seconds']):
   # Defaults on resume use the immutable recorded budgets; no accidental scheduler reset.
   print('Resume uses stored budgets and scheduler, ignoring launch-time defaults')
  state.update(pid=os.getpid(),pid_birth=psutil.Process().create_time(),last_error=None)
  stopped=[False];child=[None]
  def log(message):
   line=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+message
   print(line,flush=True)
   with (root/'pipeline.log').open('a') as f:f.write(line+'\n')
  def save():atomic_json(root/'pipeline.json',state)
  def handle(*_):
   stopped[0]=True
   if child[0] is not None and child[0].poll() is None:os.killpg(child[0].pid,signal.SIGTERM)
  signal.signal(signal.SIGINT,handle);signal.signal(signal.SIGTERM,handle)
  save();(root/'pid').write_text(str(os.getpid()));log('Experiment '+str(root))
  total_deadline=state['created']+state['plan']['total_seconds']
  pre_deadline=state['created']+state['plan']['pretraining_seconds']
  def stage(name,cmd,deadline,required=None):
   if name in state['completed']:
    if required and not Path(required).exists():raise RuntimeError(f'Completed {name} artifact missing')
    return
   if stopped[0]:raise InterruptedError('Operator stop')
   if deadline-time.time()<30:raise TimeoutError(f'Insufficient reserved time for {name}')
   state['phase']=name;save();log('Starting '+name)
   with (root/f'{name}.log').open('a') as f:
    child[0]=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(owner.fileno(),),env=os.environ|{'PYTHONUNBUFFERED':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
    signaled=False
    while child[0].poll() is None:
     if time.time()>deadline-90 and not signaled:
      os.killpg(child[0].pid,signal.SIGTERM);signaled=True
     if time.time()>deadline:
      os.killpg(child[0].pid,signal.SIGKILL);child[0].wait();raise TimeoutError(name+' exceeded its deadline')
     time.sleep(.5)
    code=child[0].returncode;child[0]=None
   if stopped[0]:raise InterruptedError('Operator stop; latest checkpoint saved if the child reached a boundary')
   if code:raise RuntimeError(f'{name} failed with status {code}; see {name}.log')
   if required and not Path(required).exists():raise RuntimeError(f'{name} produced no verified artifact')
   state['completed'].append(name);save();log('Finished '+name)
  try:
   config_path=root/'pretraining.yaml';pre=root/'pretraining'
   if not config_path.exists():
    cfg.update(output=str(pre),max_steps=state['plan']['planned_optimizer_steps'],warmup_steps=state['plan']['warmup_steps'],
     wall_seconds=state['plan']['pretraining_seconds'],final_save_reserve_seconds=180)
    config_path.write_text(yaml.safe_dump(cfg,sort_keys=False));atomic_json(root/'budget.json',state['plan']);atomic_json(root/'dataset-snapshot.json',m)
    shutil=__import__('shutil');shutil.copy2(REPO/'docs/final-benchmark.json',root/'throughput-calibration.json')
   if 'pretraining' not in state['completed']:
    latest=pre/'last.pt';cmd=[str(PYTHON),'-u','-m','training_v2.train','--config',str(config_path)]
    elapsed=0.
    if latest.exists():
     saved=torch.load(latest,map_location='cpu',weights_only=False);elapsed=saved['state']['elapsed'];del saved
     cmd+=['--resume',str(latest)]
    remaining=pre_deadline-time.time()
    if remaining>180:
     cmd+=['--set',f'wall_seconds={elapsed+remaining}']
     stage('pretraining',cmd,pre_deadline,latest)
    elif latest.exists():state['completed'].append('pretraining');save()
    else:raise TimeoutError('No pretraining budget/checkpoint remains')
   if 'post_started' not in state:state['post_started']=time.time();save()
   post_deadline=min(total_deadline,state['post_started']+state['plan']['posttraining_seconds'])
   work_deadline=post_deadline-min(600,state['plan']['posttraining_seconds']*.2)
   checkpoint=pre/'best.pt' if (pre/'best.pt').exists() else pre/'last.pt'
   reference=root/'reference'
   stage('reference_export',[str(PYTHON),'-m','scripts.export_reference','--checkpoint',str(checkpoint),'--output',str(reference)],work_deadline,reference/'reference.json')
   for bits in (4,8):
    name=f'int{bits}_ptq';destination=root/name
    if name not in state['completed'] and destination.exists():destination.rename(root/(name+'-partial-'+str(int(time.time()))))
    if bits==8 and work_deadline-time.time()<300:log('Skipping optional INT8: final-export reserve');continue
    stage(name,[str(QUANT),'-m','scripts.export_deployment','--model',str(reference),'--output',str(destination),'--cache',str(Path(cfg['cache']).resolve()),'--bits',str(bits)],work_deadline,destination/'deployment.json')
   state['qat']=dict(status='skipped',max_seconds=state['plan']['posttraining_seconds'],initial_lr=1e-5,
    reason=cap['qat_decision'],fallback='int4_ptq',fake_quant_is_not_deployment=True)
   reference_eval=root/'reference-evaluation'
   if 'reference_evaluation' not in state['completed'] and work_deadline-time.time()>120:
    stage('reference_evaluation',[str(PYTHON),'-m','scripts.surface_benchmark','--model',str(reference),'--backend','pytorch','--cache',cfg['cache'],'--output',str(reference_eval),'--tokens','64'],work_deadline,reference_eval/'benchmark.json')
   comparison={}
   for name,path in [('reference',reference_eval/'benchmark.json'),('int4',root/'int4_ptq/deployment.json'),('int8',root/'int8_ptq/deployment.json')]:
    if path.exists():comparison[name]=json.loads(path.read_text())
   if 'reference' in comparison:
    for name in ('int4','int8'):
     if name in comparison:comparison[name]['validation_probe_nll_delta']=comparison[name]['validation_probe_nll']-comparison['reference']['validation_probe_nll']
   atomic_json(root/'quantization-comparison.json',comparison)
   atomic_json(root/'final.json',dict(deployment=str(root/'int4_ptq'),high_precision=str(reference),qat=state['qat'],
    actual_total_seconds=time.time()-state['created'],budget_seconds=state['plan']['total_seconds'],test_split_used=False))
   state.update(phase='complete',finished=time.time());save();log('Complete; final deployment '+str(root/'int4_ptq'))
  except InterruptedError as error:
   state.update(phase='paused',last_error=str(error));save();log(str(error))
  except Exception as error:
   state.update(phase='failed',last_error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());save();log(state['last_error']);raise


if __name__=='__main__':
 os.chdir(REPO)
 p=argparse.ArgumentParser();p.add_argument('--pretrain-seconds',type=int,default=46800);p.add_argument('--qat-seconds',type=int,default=3600)
 p.add_argument('--output-base',default='../midicreator-data/experiments');p.add_argument('--resume');p.add_argument('--check',action='store_true');p.add_argument('--status');p.add_argument('--stop',action='store_true')
 args=p.parse_args()
 if args.status:status(args.status,args.stop)
 else:execute(args)
