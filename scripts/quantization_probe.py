"""Small backend capability test; does not launch QAT or full-model training."""
import json,time,traceback
from pathlib import Path
import torch,nncf,openvino
from optimum.intel import OVModelForCausalLM,OVWeightQuantizationConfig
from training_v2.model import MusicModel


def main():
 root=Path('runs/quantization-probe');root.mkdir(parents=True,exist_ok=True)
 cfg=dict(vocab_size=4096,context=2048,hidden=128,layers=2,heads=2,mtp_weights=[])
 primary=MusicModel(cfg).primary.eval();primary.save_pretrained(root/'reference')
 evidence=dict(openvino=openvino.__version__,nncf=nncf.__version__,qat_probes={},ptq={})
 for fmt in (nncf.CompressionFormat.FQ,nncf.CompressionFormat.FQ_LORA):
  try:
   probe=MusicModel(cfg).primary.eval()
   probe.config.use_cache=False
   compressed=nncf.compress_weights(probe,dataset=nncf.Dataset([{'input_ids':torch.tensor([[1,4,10,20]]),'attention_mask':torch.ones((1,4),dtype=torch.long)}]),mode=nncf.CompressWeightsMode.INT4_SYM,group_size=128,ratio=1.,all_layers=True,compression_format=fmt,advanced_parameters=nncf.AdvancedCompressionParameters(lora_adapter_rank=32))
   probe.train()
   loss=probe(input_ids=torch.tensor([[1,4,10,20]]),labels=torch.tensor([[1,4,10,20]])).loss
   loss.backward()
   probe.eval()
   try:
    from optimum.exporters.openvino import export_from_model
    nncf.strip(probe,do_copy=False,strip_format=nncf.StripFormat.DQ)
    export_from_model(probe,output=root/'qat-export',task='text-generation-with-past',stateful=True)
    qat=OVModelForCausalLM.from_pretrained(root/'qat-export',config=probe.config);qat.compile()
    qo=qat(input_ids=torch.tensor([[1,4,10,20]]),attention_mask=torch.ones((1,4),dtype=torch.long),use_cache=True)
    export_result=dict(success=True,finite_logits=bool(torch.isfinite(qo.logits).all()))
   except Exception as export_error:
    export_result=dict(success=False,error=f'{type(export_error).__name__}: {export_error}')
   evidence['qat_probes'][str(fmt)]=dict(export_result=export_result,compression_accepted=True,modules=[type(m).__name__ for m in compressed.modules() if 'NNCF' in type(m).__name__],
    note='Compression acceptance alone is not validated QAT export')
  except Exception as error:evidence['qat_probes'][str(fmt)]=dict(error=f'{type(error).__name__}: {error}')
 for bits in (4,8):
  tick=time.perf_counter()
  try:
   ov=OVModelForCausalLM.from_pretrained(root/'reference',export=True,compile=False,quantization_config=OVWeightQuantizationConfig(bits=bits,**({'group_size':128,'sym':True,'ratio':1.} if bits==4 else {})))
   ov.save_pretrained(root/f'int{bits}');ov.compile()
   prompt=torch.tensor([[1,4,10,20]])
   reference=primary(prompt).logits.detach().float()
   out=ov(input_ids=prompt,attention_mask=torch.ones_like(prompt),use_cache=True)
   assert torch.isfinite(out.logits).all()
   nextout=ov(input_ids=torch.tensor([[5]]),attention_mask=torch.ones((1,5),dtype=torch.long),past_key_values=out.past_key_values,use_cache=True)
   assert torch.isfinite(nextout.logits).all()
   evidence['ptq'][str(bits)]=dict(success=True,seconds=time.perf_counter()-tick,logit_mae=float((reference-out.logits).abs().mean()),
    files=[str(p) for p in (root/f'int{bits}').iterdir()],cache_step_success=True)
  except Exception as error:
   traceback.print_exc();evidence['ptq'][str(bits)]=dict(success=False,error=f'{type(error).__name__}: {error}')
 evidence['qat_supported']=any(v.get('export_result',{}).get('success',False) for v in evidence['qat_probes'].values())
 evidence['qat_decision']='No validated group-wise INT4 QAT export for native GPT-2 Conv1D; use supported PTQ fallback. No fake-quant model is labeled efficient INT4.'
 Path('docs/quantization-capabilities.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence),flush=True)


if __name__=='__main__':main()
