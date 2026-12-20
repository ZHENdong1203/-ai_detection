"""Offline paired 2x2 baseline analysis. Never invokes inference APIs."""
import csv, io, json, random
from collections import Counter, defaultdict
from pathlib import Path
from .error_analysis import classify
from .paired_evaluation import audit as pair_audit

SLOTS=('gpt_image','gpt_context','qwen_image','qwen_context')

def load_predictions(path):
    latest={}
    for n,line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip(): continue
        r=json.loads(line)
        k=str(r.get('image_id',''))
        if not k: continue
        if r.get('status')=='ok' or k not in latest or latest[k].get('status')!='ok': latest[k]=r
    return latest

def metrics(rows):
    valid=[r for r in rows if r.get('status')=='ok' and r.get('label') in (0,1) and r.get('prediction') in (0,1)]
    c=Counter(classify(r) for r in valid)
    tp,tn,fp,fn=(c[k] for k in ('TP','TN','FP','FN'))
    div=lambda a,b: a/b if b else None
    pr=div(tp,tp+fp); re=div(tp,tp+fn); hr=div(tn,tn+fn); hp=div(tn,tn+fp)
    f1=lambda p,r: 2*p*r/(p+r) if p is not None and r is not None and p+r else 0
    return dict(n=len(valid),failed=len(rows)-len(valid),tp=tp,tn=tn,fp=fp,fn=fn,accuracy=div(tp+tn,len(valid)),ai_precision=pr,ai_recall=re,human_fpr=div(fp,fp+tn),balanced_accuracy=(re+hp)/2 if re is not None and hp is not None else None,macro_f1=(f1(pr,re)+f1(hr,hp))/2)

def analyze(paths,seed=42,n_samples=250):
    runs={slot:load_predictions(paths[slot]) for slot in SLOTS}
    configs={}
    for slot,path in paths.items():
        cp=Path(path).parent/'config.json'
        if cp.exists():
            configs[slot]=json.loads(cp.read_text(encoding='utf-8'))
            if configs[slot].get('method','baseline')!='baseline':raise ValueError('四组基础 Baseline 分析仅接受 Direct 结果；增强方法请使用增强 Baseline 对比页面。')
    pairing=pair_audit({s:list(v.values()) for s,v in runs.items()},configs)
    common=set.intersection(*(set(x) for x in runs.values()))
    mismatches=[]; paired=[];paired_ids=set(pairing['common'])
    for key in sorted(common):
        rs=[runs[s][key] for s in SLOTS]
        if len({str(r.get('label')) for r in rs})!=1 or len({str(r.get('candidate_id')) for r in rs})!=1:
            mismatches.append(key);continue
        if key not in paired_ids:continue
        row={k:rs[0].get(k,'') for k in ('image_id','candidate_id','paper_id','image_path','label','generator','mode','caption','context')}
        for slot,r in zip(SLOTS,rs):
            row[slot+'_prediction']=r['prediction'];row[slot+'_error']=classify(r)
            row[slot+'_correct']=int(r['prediction']==r['label'])
            row[slot+'_confidence']=r.get('confidence');row[slot+'_reasoning']=r.get('reasoning','')
        row['correct_count']=sum(row[s+'_correct'] for s in SLOTS)
        row['shared_fn']=int(row['label']==1 and row['correct_count']==0)
        row['shared_tp']=int(row['label']==1 and row['correct_count']==4)
        row['gpt_context_change']=change(row,'gpt_image','gpt_context')
        row['qwen_context_change']=change(row,'qwen_image','qwen_context')
        row['model_disagreement']=int(any(row[a+'_prediction']!=row[b+'_prediction'] for a,b in [('gpt_image','qwen_image'),('gpt_context','qwen_context')]))
        paired.append(row)
    scores=[dict(baseline=s,**metrics([runs[s][r['image_id']] for r in paired])) for s in SLOTS]
    group=[]
    for s in SLOTS:
        for dim in ('generator','mode'):
            vals=sorted({str(r.get(dim) or 'Human') for r in (runs[s][i['image_id']] for i in paired) if r.get('label')==1})
            for v in vals:
                rr=[r for r in (runs[s][i['image_id']] for i in paired) if r.get('label')==1 and str(r.get(dim) or 'Human')==v]
                group.append(dict(baseline=s,dimension=dim,value=v,**metrics(rr)))
    transitions=[]
    for model in ('gpt','qwen'):
        count=Counter(r[model+'_context_change'] for r in paired)
        for state in ('corrected','regressed','unchanged_correct','unchanged_wrong'):
            transitions.append(dict(model=model,transition=state,n=count[state]))
    samples=sample_annotation(paired,seed,n_samples)
    audit={'total_ids_by_run':{s:len(runs[s]) for s in SLOTS},'common_ids':len(common),'paired_valid':len(paired),'label_or_candidate_mismatch':mismatches[:100], 'mismatch_count':len(mismatches),'excluded_common':len(common)-len(paired)-len(mismatches),'shared_frozen_set':pairing['shared'],'hash_conflicts':pairing['hash_conflicts'],'unverified_hashes':pairing['unverified'],'full_sample':pairing['full']}
    return {'paired':paired,'scores':scores,'groups':group,'transitions':transitions,'samples':samples,'audit':audit}

def change(r,a,b):
    x,y=r[a+'_correct'],r[b+'_correct']
    return 'corrected' if not x and y else 'regressed' if x and not y else 'unchanged_correct' if x else 'unchanged_wrong'

def sample_annotation(rows,seed=42,limit=250):
    rng=random.Random(seed); selected=[]; used=set()
    pools=[('shared_fn',60,lambda r:r['shared_fn']),('context_corrected',40,lambda r:'corrected' in (r['gpt_context_change'],r['qwen_context_change'])),('context_regressed',40,lambda r:'regressed' in (r['gpt_context_change'],r['qwen_context_change'])),('model_disagreement',40,lambda r:r['model_disagreement']),('shared_tp',30,lambda r:r['shared_tp']),('human',40,lambda r:r['label']==0)]
    for name,quota,pred in pools:
        candidates=[r for r in rows if pred(r) and r['image_id'] not in used]
        # Spread across generators/modes rather than taking a contiguous run.
        buckets=defaultdict(list)
        for r in candidates:buckets[(str(r.get('generator')),str(r.get('mode')))].append(r)
        for v in buckets.values():rng.shuffle(v)
        keys=list(buckets);rng.shuffle(keys)
        picked=[]
        while keys and len(picked)<quota:
            for k in keys[:]:
                if len(picked)>=quota:break
                if buckets[k]:picked.append(buckets[k].pop())
                if not buckets[k]:keys.remove(k)
        for r in picked:
            used.add(r['image_id']);selected.append({'image_id':r['image_id'],'candidate_id':r.get('candidate_id'),'image_path':r.get('image_path'),'stratum':name})
    if len(selected)<limit:
        extra=[r for r in rows if r['image_id'] not in used];rng.shuffle(extra)
        selected.extend({'image_id':r['image_id'],'candidate_id':r.get('candidate_id'),'image_path':r.get('image_path'),'stratum':'supplement'} for r in extra[:limit-len(selected)])
    return selected[:limit]

def to_csv(rows):
    buf=io.StringIO();fields=list(dict.fromkeys(k for r in rows for k in r))
    if fields:
        w=csv.DictWriter(buf,fieldnames=fields);w.writeheader();w.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')

def export(result,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    names={'paired':'paired_predictions.csv','scores':'baseline_comparison.csv','groups':'group_comparison.csv','transitions':'error_transitions.csv','samples':'annotation_samples.csv'}
    for key,name in names.items(): (folder/name).write_bytes(to_csv(result[key]))
    (folder/'audit.json').write_text(json.dumps(result['audit'],ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'shared_errors.csv').write_bytes(to_csv([r for r in result['paired'] if r['shared_fn'] or r['model_disagreement']]))
    return folder
