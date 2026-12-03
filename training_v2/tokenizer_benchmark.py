"""Train native MidiTok BPE on official training MIDI; benchmark without mutating REMI."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import numpy as np
from miditok import REMI, TokSequence
from symusic import Score
from .data import starts, validate_manifest
from .tokenization import base_sequence


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(root):
    rows=[(str(p.relative_to(root)),digest(p)) for p in sorted(root.iterdir()) if p.is_file()]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def quantiles(values):
    return dict(zip(('min','p05','median','p95','max'),map(float,np.percentile(values,[0,5,50,95,100]))))


def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)); temporary.replace(path)


def special_ids(tokenizer):
    result={}
    for name in ('PAD_None','BOS_None','EOS_None','MASK_None'):
        seq=TokSequence(ids=[tokenizer[name]])
        if tokenizer.is_trained: tokenizer.encode_token_ids(seq)
        if len(seq.ids)!=1: raise ValueError('Special token was merged')
        result[name]=seq.ids[0]
    if list(result.values())!=[0,1,2,3]:
        raise ValueError('Unexpected special IDs; existing model/cache contract requires 0,1,2,3')
    return result


def encode_cached(tokenizer, ids):
    body=TokSequence(ids=[int(i) for i in ids[1:-1]])
    if tokenizer.is_trained: tokenizer.encode_token_ids(body)
    return np.asarray([1]+body.ids+[2],dtype=np.int32)


def expansions(tokenizer):
    lengths=[]
    for i in range(len(tokenizer)):
        seq=TokSequence(ids=[i],are_ids_encoded=tokenizer.is_trained)
        if tokenizer.is_trained: tokenizer.decode_token_ids(seq)
        if i not in (0,1,2,3) and any(x in (0,1,2,3) for x in seq.ids):
            raise ValueError('Special token embedded in a learned merge')
        lengths.append(len(seq.ids))
    return np.asarray(lengths,dtype=np.int64)


def event_seconds(sequence, decoded, encoder_tpq):
    ticks=np.asarray([e.time for e in sequence.events],dtype=np.float64)*decoded.ticks_per_quarter/encoder_tpq
    tempos=list(decoded.tempos)
    if not tempos or tempos[0].time!=0: raise ValueError('Missing initial tempo')
    positions=np.asarray([t.time for t in tempos],dtype=np.float64)
    rates=np.asarray([60./t.qpm/decoded.ticks_per_quarter for t in tempos])
    elapsed=np.r_[0.,np.cumsum(np.diff(positions)*rates[:-1])]
    indices=np.searchsorted(positions,ticks,side='right')-1
    return elapsed[indices]+(ticks-positions[indices])*rates[indices]


def prepare_reference(manifest, baseline, raw, output):
    """Measured onset timestamps and serialized baseline reconstruction for all pieces."""
    t=REMI(params=baseline/'tokenizer.json')
    folder=output/'reference'; folder.mkdir(parents=True,exist_ok=True)
    metadata=[]
    for i,row in enumerate(manifest['pieces']):
        path=raw/row['source']
        if digest(path)!=row['sha256']: raise ValueError('Raw MIDI checksum mismatch')
        processed=t.preprocess_score(Score(path))
        seq=t.encode(processed,encode_ids=False,no_preprocess_score=True)[0]
        expected=np.load(baseline/row['cache'])
        if seq.ids!=expected[1:-1].tolist() or len(seq.events)!=len(seq.ids):
            raise ValueError('Baseline representation/event alignment changed')
        score=t.decode([TokSequence(ids=list(seq.ids))])
        seconds=event_seconds(seq,score,processed.ticks_per_quarter)
        np.save(folder/(row['cache']),seconds)
        metadata.append(dict(source=row['source'],midi_sha256=hashlib.sha256(score.dumps_midi()).hexdigest()))
        if (i+1)%200==0: print('reference',i+1,flush=True)
    atomic_json(folder/'metadata.json',metadata)
    return {r['source']:r['midi_sha256'] for r in metadata}


def probe_rows(rows, per_split):
    chosen=[]
    for split in ('train','validation','test'):
        group=sorted((r for r in rows if r['split']==split),key=lambda r:(r['tokens'],r['source']))
        indices=np.linspace(0,len(group)-1,min(per_split,len(group))).round().astype(int)
        chosen.extend(group[i] for i in indices)
    return chosen


def throughput(tokenizer, manifest, baseline, cache, raw, rows, repeats):
    # Warm file/decoder caches once. Return median corpus time, not best timing.
    encode_times=[];decode_times=[]
    tokens=sum(r['tokens'] for r in rows)
    duration=sum(r['duration'] for r in rows)
    encoded={r['source']:np.load(cache/r['cache']).tolist() for r in rows}
    for repeat in range(repeats+1):
        start=time.perf_counter()
        for row in rows:
            seq=tokenizer.encode(raw/row['source'])[0]
            if [1]+seq.ids+[2]!=encoded[row['source']]: raise ValueError('Native MIDI encoding differs from cached encoding')
        encode_time=time.perf_counter()-start
        start=time.perf_counter()
        for row in rows:
            tokenizer.decode([base_sequence(tokenizer,encoded[row['source']])])
        decode_time=time.perf_counter()-start
        if repeat:
            encode_times.append(encode_time);decode_times.append(decode_time)
    enc=float(np.median(encode_times));dec=float(np.median(decode_times))
    return dict(files=len(rows),repeats=repeats,sources=[r['source'] for r in rows],
        musical_seconds=duration,model_tokens=tokens,encode_seconds_repeats=encode_times,
        decode_seconds_repeats=decode_times,encode_files_per_second=len(rows)/enc,
        decode_files_per_second=len(rows)/dec,encode_model_tokens_per_second=tokens/enc,
        decode_model_tokens_per_second=tokens/dec,encode_musical_seconds_per_second=duration/enc,
        decode_musical_seconds_per_second=duration/dec)


def model_counts(vocab_size):
    # Count the actual implementation on meta tensors, without allocating model weights.
    import torch
    from .model import MusicModel
    counts={}
    for name,hidden,heads in [('standard',768,12),('edge',512,8)]:
        counts[name]={}
        for mtp in (False,True):
            with torch.device('meta'):
                model=MusicModel(dict(vocab_size=vocab_size,context=512,hidden=hidden,layers=6,heads=heads,mtp_weights=[.3,.1] if mtp else []))
            n=sum(p.numel() for p in model.parameters())
            counts[name]['mtp' if mtp else 'primary']=n
            base=43279104 if name=='standard' else 19415552
            if not mtp: counts[name]['primary_overhead']=n-base
            del model
    return counts


def measure(name, tokenizer, cache, manifest, baseline, base_manifest, raw, reference, output, probes, repeats, train_seconds=None):
    freq={s:Counter() for s in ('train','validation','test')}
    split_tokens=Counter();base_tokens=Counter();densities={s:[] for s in freq}
    coverage={str(c):{s:[] for s in freq} for c in (256,512,1024)}
    expansion=expansions(tokenizer)
    compression_encode=0.;compression_decode=0.; fidelity=0
    rows=[]
    for i,row in enumerate(base_manifest['pieces']):
        original=np.load(baseline/row['cache'])
        if tokenizer.is_trained:
            tick=time.perf_counter(); ids=encode_cached(tokenizer,original); compression_encode+=time.perf_counter()-tick
            file=hashlib.sha256((manifest['tokenizer_fingerprint']+row['sha256']).encode()).hexdigest()+'.npy'
            with (cache/(file+'.tmp')).open('wb') as f: np.save(f,ids)
            (cache/(file+'.tmp')).replace(cache/file)
        else: ids=original;file=row['cache']
        tick=time.perf_counter();seq=base_sequence(tokenizer,ids);compression_decode+=time.perf_counter()-tick
        if seq.ids!=original[1:-1].tolist(): raise ValueError('BPE expansion is not lossless')
        score=tokenizer.decode([seq])
        if hashlib.sha256(score.dumps_midi()).hexdigest()!=reference[row['source']]:
            raise ValueError('Reconstructed MIDI differs from REMI baseline')
        fidelity+=1
        split=row['split'];freq[split].update(map(int,ids));split_tokens[split]+=len(ids);base_tokens[split]+=len(original)
        densities[split].append(len(ids)/row['duration'])
        updated=row|dict(tokens=len(ids),cache=file);rows.append(updated)
        # Map complete model-token windows back to the baseline event-onset timeline.
        seconds=np.load(output/'reference'/row['cache'])
        body=ids[1:-1];ends=np.cumsum(expansion[body]);begins=np.r_[0,ends[:-1]]
        # BOS/EOS have no musical span; anchor them to the adjacent event onset.
        begin=np.r_[0,begins,len(seconds)-1];end=np.r_[1,ends,len(seconds)]
        for context in (256,512,1024):
            for start in range(0,len(ids)-context+1,context-1):
                segment=seconds[int(begin[start]):int(end[start+context-1])]
                coverage[str(context)][split].append(float(segment.max()-segment.min()))
        if (i+1)%200==0: print(name,i+1,flush=True)
    if tokenizer.is_trained:
        manifest['pieces']=rows
        validate_manifest(manifest)
        atomic_json(cache/'manifest.json',manifest)
    chosen_sources={r['source'] for r in probes}
    probes=[r for r in rows if r['source'] in chosen_sources]
    total=sum(split_tokens.values());duration=sum(r['duration'] for r in rows)
    overall=sum(freq.values(),Counter())
    stats=dict(name=name,vocab_size=len(tokenizer),cache=str(cache),tokenizer_fingerprint=manifest['tokenizer_fingerprint'],
        split_tokens=dict(split_tokens),total_tokens=total,duration_seconds=duration,
        compression_ratio=sum(base_tokens.values())/total,token_reduction_fraction=1-total/sum(base_tokens.values()),
        split_compression_ratio={s:base_tokens[s]/split_tokens[s] for s in freq},
        tokens_per_musical_second=total/duration,
        split_tokens_per_musical_second={s:split_tokens[s]/sum(r['duration'] for r in rows if r['split']==s) for s in freq},
        per_piece_density_quantiles={s:quantiles(densities[s]) for s in freq},
        context_seconds_density_estimate={str(c):c*duration/total for c in (256,512,1024)},
        context_seconds_measured={c:{s:dict(windows=len(values),**quantiles(values)) for s,values in groups.items()} for c,groups in coverage.items()},
        roundtrip=dict(base_id_exact_files=fidelity,midi_serialization_exact_files=fidelity,total_files=len(rows)),
        utilized_ids=len(overall),train_utilized_ids=len(freq['train']),vocabulary_utilization=len(overall)/len(tokenizer),
        token_frequency={s:{str(i):counts[i] for i in range(len(tokenizer))} for s,counts in freq.items()},
        special_token_counts={s:overall[i] for s,i in special_ids(tokenizer).items()},
        model_parameters=model_counts(len(tokenizer)),bpe_training_seconds=train_seconds,
        corpus_cached_remi_encode_seconds=compression_encode if tokenizer.is_trained else None,
        corpus_expansion_seconds=compression_decode if tokenizer.is_trained else None,
        throughput=throughput(tokenizer,manifest,baseline,cache,raw,probes,repeats))
    atomic_json(output/f'{name}-results.json',stats)
    return stats


def run(args):
    baseline=Path(args.baseline);output=Path(args.output);raw=Path(args.raw)
    artifacts=Path(args.artifacts)
    if args.repeats<1 or args.probes_per_split<1 or len(set(args.sizes))!=len(args.sizes) or any(size<=465 for size in args.sizes):
        raise ValueError('Require positive repeats/probes and distinct vocabulary targets above 465')
    if artifacts.resolve().is_relative_to(baseline.resolve()):
        raise ValueError('Tokenizer artifacts must be separate from the REMI baseline')
    if output.resolve()==baseline.resolve() or output.resolve().is_relative_to(baseline.resolve()):
        raise ValueError('BPE output must be separate from the REMI baseline')
    # Never overwrite previously trained BPE models or partial experiment outputs.
    output.mkdir(parents=True,exist_ok=False)
    artifacts.mkdir(parents=True,exist_ok=True)
    before=inventory(baseline)
    original_config=digest('configs/tokenizer-v2.json')
    manifest=json.loads((baseline/'manifest.json').read_text())
    validate_manifest(manifest)
    import csv
    with (raw/'maestro-v3.0.0.csv').open() as f: official=list(csv.DictReader(f))
    official_train={r['midi_filename'] for r in official if r['split']=='train'}
    train_rows=sorted((r for r in manifest['pieces'] if r['split']=='train'),key=lambda r:r['source'])
    if {r['source'] for r in train_rows}!=official_train: raise ValueError('Training sources differ from official train split')
    for row in train_rows:
        if digest(raw/row['source'])!=row['sha256']: raise ValueError('Training source checksum mismatch')
    corpus=[dict(source=r['source'],sha256=r['sha256'],split='train') for r in train_rows]
    sources_path=artifacts/'training_sources.json'
    if sources_path.exists():
        if json.loads(sources_path.read_text())!=corpus:
            raise ValueError('Refusing to replace an existing training-corpus audit')
    else:
        atomic_json(sources_path,corpus)
    provenance=dict(corpus_sha256=hashlib.sha256(json.dumps(corpus,sort_keys=True).encode()).hexdigest(),
        training_files=len(corpus),encode_ids_split='no',min_frequency=2,
        baseline_inventory_sha256=before,baseline_tokenizer_sha256=digest(baseline/'tokenizer.json'))
    tokenizers=[]
    for size in args.sizes:
        artifact=artifacts/f'{size}.json'
        provenance_path=artifacts/'provenance.json'
        recorded=json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
        if artifact.exists():
            if not args.reuse_trained: raise FileExistsError(f'Refusing to overwrite {artifact}; use --reuse-trained or a fresh artifact directory')
            record=recorded.get(str(size),{})
            if (record.get('tokenizer_sha256')!=digest(artifact)
                    or record.get('corpus_sha256')!=provenance['corpus_sha256']
                    or record.get('baseline_tokenizer_sha256')!=provenance['baseline_tokenizer_sha256']):
                raise ValueError('Saved BPE artifact/corpus provenance mismatch')
            training_seconds=record['training_seconds']
        else:
            tokenizer=REMI(params=baseline/'tokenizer.json')
            tokenizer.config.encode_ids_split='no'
            tick=time.perf_counter()
            tokenizer.train(vocab_size=size,model='BPE',files_paths=[raw/r['source'] for r in train_rows],min_frequency=2)
            training_seconds=time.perf_counter()-tick
            special_ids(tokenizer)
            tokenizer.save(artifact)
            recorded[str(size)]=provenance|dict(tokenizer_sha256=digest(artifact),training_seconds=training_seconds)
            atomic_json(provenance_path,recorded)
        # Reload the exact serialized artifact used for both training and deployment.
        tokenizer=REMI(params=artifact)
        cache=output/f'cache-{size}';cache.mkdir()
        (cache/'tokenizer.json').write_bytes(artifact.read_bytes())
        atomic_json(cache/'vocabulary.json',tokenizer.vocab_model)
        m={k:v for k,v in manifest.items() if k!='pieces'}
        m.update(tokenizer_fingerprint=digest(artifact),vocab_size=len(tokenizer),special_tokens=special_ids(tokenizer),
                 tokenizer_model='BPE',bpe_training=provenance|dict(target_vocab_size=size,training_seconds=training_seconds),pieces=[])
        tokenizers.append((size,tokenizer,cache,m,training_seconds))
        print('trained',size,len(tokenizer),training_seconds,flush=True)
    reference=prepare_reference(manifest,baseline,raw,output)
    probes=probe_rows(manifest['pieces'],args.probes_per_split)
    stats=[measure('remi',REMI(params=baseline/'tokenizer.json'),baseline,manifest,baseline,manifest,raw,reference,output,probes,args.repeats)]
    for size,tokenizer,cache,m,seconds in tokenizers:
        stats.append(measure(f'bpe-{size}',tokenizer,cache,m,baseline,manifest,raw,reference,output,probes,args.repeats,seconds))
    after=inventory(baseline)
    if before!=after or digest('configs/tokenizer-v2.json')!=original_config:
        raise RuntimeError('Baseline contents changed')
    result=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),environment=dict(python=platform.python_version(),
        machine=platform.machine(),packages={n:importlib.metadata.version(n) for n in ('miditok','symusic','tokenizers','torch','transformers')}),
        provenance=provenance,baseline_inventory_after_sha256=after,baseline_preserved=before==after,results=stats)
    atomic_json(args.report,result)
    print('report',args.report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',default='../midicreator-data/cache')
    p.add_argument('--raw',default='../midicreator-data/raw/maestro-v3.0.0')
    p.add_argument('--output',default='../midicreator-data/bpe')
    p.add_argument('--artifacts',default='tokenizer/bpe')
    p.add_argument('--sizes',nargs='+',type=int,default=[1024,2048,4096])
    p.add_argument('--reuse-trained',action='store_true',help='Use saved native BPE artifacts only after verifying their corpus/model provenance')
    p.add_argument('--probes-per-split',type=int,default=8)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--report',default='docs/tokenizer-benchmark.json')
    run(p.parse_args())
