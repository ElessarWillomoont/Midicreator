"""Recompute onset coverage from saved caches without refitting or retokenizing BPE."""
import argparse
import json
from pathlib import Path
import numpy as np
from miditok import REMI
from training_v2.tokenizer_benchmark import prepare_reference, expansions, quantiles, atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',default='docs/tokenizer-benchmark.json');a=p.parse_args()
    report=json.loads(Path(a.report).read_text())
    baseline=Path(report['results'][0]['cache'])
    manifest=json.loads((baseline/'manifest.json').read_text())
    root=Path(report['results'][1]['cache']).parent
    prepare_reference(manifest,baseline,Path('../midicreator-data/raw/maestro-v3.0.0'),root)
    for result in report['results']:
        cache=Path(result['cache']);m=json.loads((cache/'manifest.json').read_text())
        tokenizer=REMI(params=cache/'tokenizer.json');lengths=expansions(tokenizer)
        by_source={r['source']:r for r in m['pieces']}
        coverage={str(c):{s:[] for s in ('train','validation','test')} for c in (256,512,1024)}
        for original in manifest['pieces']:
            row=by_source[original['source']];ids=np.load(cache/row['cache'])
            seconds=np.load(root/'reference'/original['cache'])
            ends=np.cumsum(lengths[ids[1:-1]]);begins=np.r_[0,ends[:-1]]
            begin=np.r_[0,begins,len(seconds)-1];end=np.r_[1,ends,len(seconds)]
            for context in (256,512,1024):
                for start in range(0,len(ids)-context+1,context-1):
                    segment=seconds[int(begin[start]):int(end[start+context-1])]
                    coverage[str(context)][row['split']].append(float(segment.max()-segment.min()))
        result['context_seconds_measured']={c:{s:dict(windows=len(v),**quantiles(v)) for s,v in groups.items()} for c,groups in coverage.items()}
        atomic_json(root/f"{result['name']}-results.json",result)
        print('coverage corrected',result['name'],flush=True)
    report['coverage_tick_resolution']='Encoder ticks explicitly rescaled to decoder TPQ before tempo-map integration'
    atomic_json(a.report,report)


if __name__=='__main__': main()
