"""Shared audit and paired evaluation (no model calls or UI dependencies)."""
import math
from .sample_manager import load, samples_for

def valid(r):
    return bool(r) and r.get('status')=='ok' and r.get('label') in (0,1) and r.get('prediction') in (0,1)

def ai_score(row):
    try:
        if 'ai_score' in row:
            s=float(row['ai_score'])
        else:
            c=float(row['confidence'])
            if not 0<=c<=1 or row.get('prediction') not in (0,1):return None
            s=c if row['prediction']==1 else 1-c
        return s if math.isfinite(s) and 0<=s<=1 else None
    except (KeyError,TypeError,ValueError):return None

def latest(rows):
    result={}
    for r in rows:
        i=str(r.get('image_id') or '')
        if i and (r.get('status')=='ok' or result.get(i,{}).get('status')!='ok'):
            result[i]=r
    return result

def state(row, expected):
    if not row:return 'missing'
    if row.get('label')!=expected.get('label'):return 'label_mismatch'
    if any(row.get(k)!=expected.get(k) for k in ('dataset','candidate_id','generator','mode')):return 'metadata_mismatch'
    if expected.get('image_sha256') and row.get('image_sha256')!=expected['image_sha256']:
        return 'hash_unverified' if not row.get('image_sha256') else 'hash_mismatch'
    if row.get('status')!='ok':return 'error'
    if row.get('prediction') not in (0,1):return 'abstained'
    return 'correct' if row['prediction']==expected['label'] else 'wrong'

def full_metrics(rows, samples):
    idx=latest(rows); counts={}; class_counts={c:{'total':0,'valid':0,'correct':0,'wrong':0} for c in (0,1)}
    for r in samples:
        k=state(idx.get(str(r['image_id'])),r);counts[k]=counts.get(k,0)+1
        c=class_counts[r['label']];c['total']+=1
        if k in ('correct','wrong'):c['valid']+=1;c[k]+=1
    n=len(samples); correct=counts.get('correct',0); valid_n=correct+counts.get('wrong',0)
    div=lambda a,b:a/b if b else None
    h,a=class_counts[0],class_counts[1]
    hr,ar=div(h['correct'],h['total']),div(a['correct'],a['total'])
    # Rejection/missing count as not correctly retrieved for their true class.
    # Precision denominator includes only actual predictions of that class.
    f1h=div(2*h['correct'],h['total']+h['correct']+a['wrong'])
    f1a=div(2*a['correct'],a['total']+a['correct']+h['wrong'])
    return dict(n=n,correct=correct,valid=valid_n,accuracy=div(correct,n),
                selective_accuracy=div(correct,valid_n),coverage=div(valid_n,n),
                abstention_rate=div(counts.get('abstained',0),n),
                balanced_accuracy=(hr+ar)/2 if hr is not None and ar is not None else None,
                macro_f1=(f1h+f1a)/2 if f1h is not None and f1a is not None else None,
                ai_recall=ar,human_recall=hr,human_fpr=div(h['wrong'],h['total']),
                human_coverage=div(h['valid'],h['total']),ai_coverage=div(a['valid'],a['total']),
                states=counts)

def mcnemar(fixed, regressed):
    n=fixed+regressed
    if not n:return 1.
    k=min(fixed,regressed)
    return min(1.,2*sum(math.exp(math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)-n*math.log(2)) for i in range(k+1)))

def audit(runs, configs=None):
    configs=configs or {}; idx={k:latest(v) for k,v in runs.items()}
    names=list(idx)
    sets=[configs.get(k,{}).get('sample_set_id') for k in names]
    shared=len(set(sets))==1 and bool(sets[0]) if sets else False
    expected={}
    if shared:
        try:expected={str(r['image_id']):r for r in samples_for(sets[0])}
        except (OSError,ValueError,KeyError):shared=False
    # Legacy or different manifests: descriptive common recorded IDs only.
    common_records=set.intersection(*(set(v) for v in idx.values())) if idx else set()
    target=set(expected) if shared else common_records
    details=[]; common=[]; conflicts=0; unverified=0; hash_conflict=0
    for i in sorted(target):
        rr=[idx[k].get(i) for k in names]; present=[r for r in rr if r]
        exp=expected.get(i) or present[0]
        label_conflict=any(r.get('label')!=exp.get('label') for r in present)
        hashes={r.get('image_sha256') for r in present if r.get('image_sha256')}
        hash_bad=len(hashes)>1 or (shared and any(h!=exp['image_sha256'] for h in hashes))
        hash_unknown=any(not r.get('image_sha256') for r in present)
        meta_bad=any(any(r.get(f)!=exp.get(f) for f in ('dataset','candidate_id','generator','mode')) for r in present)
        conflicts+=int(label_conflict or meta_bad);hash_conflict+=int(hash_bad);unverified+=int(hash_unknown)
        d={'image_id':i,'label':exp.get('label'),'image_sha256':exp.get('image_sha256'),
           'label_or_metadata_conflict':label_conflict or meta_bad,'hash_conflict':hash_bad,'hash_unverified':hash_unknown}
        for k,r in zip(names,rr):
            d[k+'_state']=state(r,exp if shared else {**exp,'image_sha256':None})
            d[k+'_prediction']=r.get('prediction') if r else None
            d[k+'_sha256']=r.get('image_sha256') if r else None
            d[k+'_ai_score']=ai_score(r) if r else None
        paired=all(valid(r) for r in rr) and not (label_conflict or meta_bad or hash_bad or (shared and hash_unknown))
        d['paired_valid']=paired
        if paired:common.append(i)
        if len(names)==2 and paired:
            d['transition']=('corrected' if d[names[0]+'_state']=='correct' and d[names[1]+'_state']=='wrong' else
                             'regressed' if d[names[0]+'_state']=='wrong' and d[names[1]+'_state']=='correct' else
                             'both_correct' if d[names[0]+'_state']=='correct' else 'both_wrong')
        details.append(d)
    full={k:full_metrics(runs[k],list(expected.values())) for k in names} if shared else {}
    return dict(shared=shared,sample_set_id=sets[0] if shared else None, target=len(target),common=common,
                indices=idx,details=details,full=full,label_conflicts=conflicts,hash_conflicts=hash_conflict,
                unverified=unverified,record_counts={k:len(v) for k,v in idx.items()})

def conclusion(agent, baseline, fixed, regressed, verified):
    if not verified:return '仅供描述性参考：样本身份或实验配置未完整验证。'
    if agent['human']==0 or agent['ai']==0:return '类别不足，无法评价综合检测能力。'
    if any(m.get(k) is None for m in (agent,baseline) for k in ('accuracy','macro_f1','recall_ai','human_fpr')):return '指标不足，无法评价综合检测能力。'
    da=agent['accuracy']-baseline['accuracy']; df=agent['macro_f1']-baseline['macro_f1']
    dr=agent['recall_ai']-baseline['recall_ai']; fpr=agent['human_fpr']-baseline['human_fpr']
    p=mcnemar(fixed,regressed)
    if dr>0 and fpr>0:return 'AI 检出率提高，但 Human 误判率上升，存在权衡，不能直接认定综合改善。'
    if da>0 and df>0 and dr>=0 and fpr<=0:
        return '共同样本核心指标改善；'+('探索性配对检验 p<0.05。' if p<.05 else '尚无充分统计证据（p≥0.05）。')
    if da<0 and df<0:return '共同样本核心指标下降。'
    if not da and not df:return '共同样本核心指标持平。'
    return '核心指标变化不一致，需结合误判率、覆盖率和独立测试评价。'
