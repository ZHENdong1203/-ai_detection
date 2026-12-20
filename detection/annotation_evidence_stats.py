"""Read-only image-level V1-V7 diagnostics joined to baseline predictions."""
from collections import Counter, defaultdict
from pathlib import Path
from .annotation_workflow import records, task_id, CATEGORIES
from .benchmark import OUT, read_jsonl

OUTCOMES = ('TP', 'FN', 'FP', 'TN')

def _binary(value):
    if isinstance(value, bool): return int(value)
    if value in (0, 1): return int(value)
    return {'ai':1, 'human':0, '1':1, '0':0}.get(str(value).strip().lower())

def _anomaly(record):
    return str(record.get('evidence_type', record.get('observation_type', ''))).strip().lower() in ('anomaly', '异常')

def annotated_dataset():
    path = OUT / 'dataset_a_split.jsonl'
    if not path.exists(): return [], {'missing_dataset': True}
    rows = read_jsonl(path)
    from .agreement import paired_labels, REVIEWERS
    by=paired_labels()
    common={t for t,r in by.items() if all(k in r for k in REVIEWERS)}
    evidence_tasks={str(x.get('task_id')) for x in records('visual_evidence')}
    matched={str(r['image_id']):r for r in rows if task_id(str(r.get('image_id'))) in common}
    return list(matched.values()), {'dataset_total':len(rows),'label_tasks':len(by),'evidence_tasks':len(evidence_tasks),'matched':len(matched),'common':len(common),'single':len(by)-len(common)}

def evidence_index():
    index=defaultdict(set)
    for r in records('visual_evidence'):
        if r.get('reviewer') not in ('A01','A02'): continue
        cat=str(r.get('category', '')).upper()
        if cat in CATEGORIES and _anomaly(r):
            index[str(r.get('task_id'))].add(cat)
    return index

def distribution(rows):
    ev=evidence_index()
    totals=Counter()
    counts=defaultdict(Counter)
    for row in rows:
        label=_binary(row.get('label'))
        if label is None: continue
        group='AI' if label else 'Human'
        totals[group]+=1
        for cat in ev.get(task_id(str(row.get('image_id'))),set()): counts[cat][group]+=1
    result=[]
    for cat,name in CATEGORIES.items():
        a,h=counts[cat]['AI'],counts[cat]['Human']
        result.append({'维度':cat,'名称':name,'AI异常图片数':a,'AI总数':totals['AI'],
                       'AI异常比例':a/totals['AI'] if totals['AI'] else None,
                       'Human异常图片数':h,'Human总数':totals['Human'],
                       'Human异常比例':h/totals['Human'] if totals['Human'] else None})
    return result,totals

def available_baselines():
    runs=OUT/'runs'
    return sorted(p.parent.name for p in runs.glob('*/predictions.jsonl') if p.is_file()) if runs.exists() else []

def outcome_table(rows,run_name):
    """Return per-category image counts by confusion cell, denominators, and audit."""
    safe=Path(run_name).name
    if safe!=run_name: raise ValueError('Invalid run name')
    path=OUT/'runs'/safe/'predictions.jsonl'
    if not path.is_file(): raise FileNotFoundError(path)
    latest={}
    for pred in read_jsonl(path):
        image_id=str(pred.get('image_id',''))
        if image_id and (pred.get('status')=='ok' or image_id not in latest):latest[image_id]=pred
    ev=evidence_index()
    totals=Counter(); by_category=defaultdict(Counter)
    audit=Counter(); detail=[]
    for row in rows:
        image_id=str(row.get('image_id'))
        pred=latest.get(image_id)
        if pred is None: audit['no_prediction']+=1;continue
        truth=_binary(row.get('label')); predicted=_binary(pred.get('prediction')); pred_truth=_binary(pred.get('label'))
        if pred.get('status')!='ok' or truth is None or predicted is None:
            audit['invalid_prediction']+=1;continue
        if pred_truth is not None and pred_truth!=truth:
            audit['label_mismatch']+=1;continue
        cell='TP' if truth==1 and predicted==1 else 'FN' if truth==1 else 'FP' if predicted==1 else 'TN'
        totals[cell]+=1
        categories=ev.get(task_id(image_id),set())
        for cat in categories:by_category[cat][cell]+=1
        detail.append({'image_id':image_id,'真实来源':'AI' if truth else 'Human','预测来源':'AI' if predicted else 'Human',
                       '结果':cell,'异常维度':','.join(sorted(categories))})
    table=[]
    for cat,name in CATEGORIES.items():
        item={'维度':cat,'名称':name}
        for cell in OUTCOMES:
            item[cell]=by_category[cat][cell]
            item[cell+'总数']=totals[cell]
            item[cell+'组内比例']=by_category[cat][cell]/totals[cell] if totals[cell] else None
        table.append(item)
    return table,totals,dict(audit),detail
