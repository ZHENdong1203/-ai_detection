from collections import Counter, defaultdict
from .annotation_workflow import records, CATEGORIES

REVIEWERS=('A01','A02')
def paired_labels():
    by=defaultdict(dict)
    for r in records('image_labels'):
        if r.get('reviewer') in REVIEWERS and r.get('status')=='completed':
            by[str(r['task_id'])][r['reviewer']]=r
    return by

def agreement(pairs):
    pairs=list(pairs); n=len(pairs)
    if not n:return {'n':0,'agreement':None,'kappa':None}
    a,b=map(Counter,zip(*pairs)); p=sum(x==y for x,y in pairs)/n
    e=sum(a[k]*b[k] for k in a.keys()|b.keys())/n**2
    return {'n':n,'agreement':p,'kappa':(p-e)/(1-e) if e<1 else None}

def analyze(ids=None):
    by=paired_labels(); ids=set(ids) if ids is not None else set(by)
    common={t:r for t,r in by.items() if t in ids and all(k in r for k in REVIEWERS)}
    detail=[]; ev=defaultdict(set); coverage=set()
    for r in records('visual_evidence'):
        key=(str(r['task_id']),r['reviewer']);coverage.add(key)
        if r.get('evidence_type')=='anomaly':ev[key].add(r.get('category'))
    for t,r in sorted(common.items()):
        a,b=(r[k] for k in REVIEWERS)
        detail.append({'task_id':t,'A01':a.get('human_prediction'),'A02':b.get('human_prediction'),'A01异常':a.get('has_anomaly'),'A02异常':b.get('has_anomaly'),'A01置信度':a.get('confidence'),'A02置信度':b.get('confidence')})
    pred=agreement((r['A01'],r['A02']) for r in detail if r['A01'] in ('AI','Human','Unsure') and r['A02'] in ('AI','Human','Unsure'))
    anomaly=agreement((r['A01异常'],r['A02异常']) for r in detail if r['A01异常'] in ('yes','no') and r['A02异常'] in ('yes','no'))
    dims=[]
    for cat in CATEGORIES:
        pairs=[(cat in ev[t,'A01'],cat in ev[t,'A02']) for t in common if all((t,k) in coverage for k in REVIEWERS)]
        both=sum(a and b for a,b in pairs); union=sum(a or b for a,b in pairs)
        dims.append({'维度':cat,**agreement(pairs),'双方均记录':both,'至少一方记录':union,'Jaccard':both/union if union else None})
    return pred,anomaly,dims,detail
