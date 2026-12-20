"""Full Dataset A expansion: audit and reuse the completed n160 run."""
import json, hashlib, math
from collections import Counter, defaultdict
from pathlib import Path
from .self_consistency import DATA, MODES, read, dump
SNAPSHOT = 'gpt-4.1-2025-04-14'

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def cohort():
    rows = [r for r in read(DATA/'dataset_a_split.jsonl') if r.get('split')=='dev']
    if len(rows)!=1040 or len({r['image_id'] for r in rows})!=1040 or Counter(r['label'] for r in rows)!=Counter({0:80,1:960}):
        raise SystemExit('Unexpected full Dataset A cohort; no API calls.')
    groups=defaultdict(list)
    for r in rows: groups[r['candidate_id']].append(r)
    strata=Counter((r['generator'],r['mode']) for r in rows if r['label']==1)
    if len(groups)!=80 or len(strata)!=12 or set(strata.values())!={80} or any(Counter(r['label'] for r in g)!=Counter({0:1,1:12}) or len({(r['generator'],r['mode']) for r in g if r['label']==1})!=12 for g in groups.values()):
        raise SystemExit('Unexpected generator or pair distribution; no API calls.')
    return sorted(rows,key=lambda r:(r['candidate_id'],r['label'],r['image_id']))

def prepare(folder, samples, oldfolder, expected_config, stages, stage_key, new_config):
    oldsamples=json.loads((oldfolder/'samples.json').read_text(encoding='utf-8-sig'))
    oldconfig=json.loads((oldfolder/'config.json').read_text(encoding='utf-8-sig'))
    full={r['image_id']:r for r in samples}
    if len(oldsamples)!=160 or len({r['image_id'] for r in oldsamples})!=160 or Counter(r['label'] for r in oldsamples)!=Counter({0:80,1:80}) or any(full.get(r['image_id'])!=r for r in oldsamples):
        raise SystemExit('Previous sample metadata differs from full cohort; no API calls.')
    expected_config=dict(expected_config,sample_hash=digest(oldsamples))
    if stage_key=='repeat': expected_config['image_ids']=[r['image_id'] for r in oldsamples]
    if oldconfig!=expected_config: raise SystemExit('Previous n160 config differs; no API calls.')
    oldlog=oldfolder/'calls.jsonl'; raw=oldlog.read_bytes(); history=read(oldlog)
    if any(r.get('status')=='unknown_usage' for r in history): raise SystemExit('Review old unknown billing first.')
    keys={(r['image_id'],m,s) for r in oldsamples for m in MODES for s in stages}
    good=[r for r in history if r.get('status')=='ok']
    actual={(r['image_id'],r['input_mode'],r[stage_key]) for r in good}
    if actual!=keys or len(good)!=len(keys) or any(r.get('returned_model')!=SNAPSHOT for r in good):
        raise SystemExit('Previous run incomplete, duplicated or model mismatch; no API calls.')
    for r in good:
        if stage_key=='repeat' or r[stage_key] in ('final','structured'):
            if r.get('prediction') not in (0,1): raise SystemExit('Invalid previous prediction')
        elif not isinstance(r.get('evidence'),dict): raise SystemExit('Missing prior evidence')
        if stage_key=='stage' and (r.get('config_version')!=2 or r.get('prompt_hash')!=oldconfig['prompt_hash'] or r.get('max_tokens')!=1024): raise SystemExit('Mixed previous stage configuration')
    oldcost=sum(r.get('estimated_usd',0) for r in history)
    provenance=dict(source=str(oldfolder.relative_to(DATA)),source_config_hash=digest(oldconfig),source_log_sha256=hashlib.sha256(raw).hexdigest(),reused_valid_calls=len(good),reused_estimated_usd=oldcost,snapshot=SNAPSHOT)
    config=dict(new_config,sample_hash=digest(samples),reuse=provenance,requested_model=SNAPSHOT)
    folder.mkdir(parents=True,exist_ok=True)
    cp=folder/'config.json'; log=folder/'calls.jsonl'
    if cp.exists() and json.loads(cp.read_text(encoding='utf-8-sig'))!=config: raise SystemExit('Full run configuration differs; preserve existing files.')
    if log.exists() and not log.read_bytes().startswith(raw): raise SystemExit('Full log does not match original reused log; no API calls.')
    if not log.exists():
        tmp=log.with_suffix('.tmp'); tmp.write_bytes(raw if raw.endswith(b'\n') else raw+b'\n'); tmp.replace(log)
    dump(cp,config); dump(folder/'samples.json',samples)
    print('Reused valid calls:',len(good),'reused estimated USD:',round(oldcost,6),'new calls initially needed:',len(samples)*len(MODES)*len(stages)-len(good))
    return config,oldcost

def add_cost_fields(folder, oldcost):
    p=folder/'cost.json'
    if p.exists():
        obj=json.loads(p.read_text(encoding='utf-8-sig')); obj['reused_estimated_usd']=oldcost; obj['new_estimated_usd']=max(0,obj['estimated_usd']-oldcost); dump(p,obj)
