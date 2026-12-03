"""Optional Surface-side INT8/INT4 PTQ; install optimum-intel[openvino] separately.

This path is experimental until verified on the target Intel machine. It never
modifies the source high-precision checkpoint and exports no MTP heads.
"""
import argparse
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--bits',type=int,choices=(4,8),default=8)
    a=p.parse_args()
    if Path(a.model).resolve()==Path(a.output).resolve():
        p.error('Output must differ from high-precision source')
    from optimum.intel import OVModelForCausalLM, OVWeightQuantizationConfig
    model=OVModelForCausalLM.from_pretrained(a.model,export=True,compile=False,
        quantization_config=OVWeightQuantizationConfig(bits=a.bits))
    model.save_pretrained(a.output)


if __name__=='__main__': main()
