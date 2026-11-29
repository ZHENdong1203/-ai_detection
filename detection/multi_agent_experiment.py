"""Resumable, configuration-locked agent/ablation experiments."""
import csv, hashlib, json, time
from pathlib import Path
from .benchmark import OUT, read_jsonl
from .experiment import evaluate
from .multi_agent import MultiAgentDetector, PROMPT_VERSION

def run(samples,provider,input_mode,ablation,run_name,progress=None,evidence_profile_version=None):
    if not run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in run_name):
        raise ValueError('Unsafe run name')
    folder=OUT/'runs'/run_name;folder.mkdir(parents=True,exist_ok=True)
    from .evidence_profile import load_profile,profile_hash
    profile=load_profile(evidence_profile_version) if evidence_profile_version else None
    detector=MultiAgentDetector(provider,input_mode,ablation,evidence_profile=profile)
    config={'method':'multi_agent','provider':provider,'input_mode':input_mode,'ablation':ablation,
            'model':detector.model,'prompt_version':PROMPT_VERSION,
            'evidence_profile_version':evidence_profile_version,'evidence_profile_hash':profile_hash(profile) if profile else None,'image_ids':sorted(str(s['image_id']) for s in samples)}
    cp=folder/'config.json'
    if cp.exists() and json.loads(cp.read_text(encoding='utf-8'))!=config:
        raise ValueError('Run ID already used with different configuration')
    cp.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    path=folder/'predictions.jsonl';previous={r['image_id']:r for r in read_jsonl(path) if r.get('status')=='ok'}
    for i,s in enumerate(samples):
        if s['image_id'] not in previous:
            try:
                start=time.monotonic();out=detector.predict(s)
                row={**s,**out,'status':'ok','latency_s':round(time.monotonic()-start,3)}
                previous[s['image_id']]=row
            except Exception as exc:row={**s,'status':'error','error':str(exc)[:1000]}
            with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        if progress:progress(i+1,len(samples))
    results=[previous[s['image_id']] for s in samples if s['image_id'] in previous]
    metrics=evaluate(results)
    metrics['cost']={'total_api_calls':sum(r.get('api_calls',0) for r in results),
       'prompt_tokens':sum(r.get('prompt_tokens',0) for r in results),
       'completion_tokens':sum(r.get('completion_tokens',0) for r in results),
       'total_latency_s':round(sum(r.get('latency_s',0) for r in results),2)}
    (folder/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    with (folder/'errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['image_id','label','prediction','ablation','reasoning','image_path']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in results:
            if r['label']!=r['prediction']:w.writerow({k:r.get(k) for k in fields})
    return results,metrics,folder
