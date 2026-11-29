"""Offline association of frozen human annotations and predictions. Never used by inference."""
import json, csv
from collections import Counter,defaultdict
from pathlib import Path
from .annotation_workflow import ROOT,records,task_id
from .benchmark import OUT,read_jsonl

def analyze(run_names):
    labels=records('image_labels');evidence=records('visual_evidence');reasoning=records('reasoning_reviews')
    by_task=defaultdict(list)
    for r in evidence:by_task[r.get('task_id')].append(r)
    label_by_task=defaultdict(list)
    for r in labels:label_by_task[r.get('task_id')].append(r)
    reason_by_task=defaultdict(list)
    for r in reasoning:reason_by_task[r.get('task_id')].append(r)
    rows=[];summary=[]
    for run in run_names:
        path=OUT/'runs'/run/'predictions.jsonl'
        if not path.exists():continue
        latest={r['image_id']:r for r in read_jsonl(path) if r.get('status')=='ok'}
        count=Counter()
        for image_id,r in latest.items():
            tid=task_id(image_id)
            ev=by_task.get(tid,[])
            if not ev and not label_by_task.get(tid):continue
            error='TP' if r['label']==1 and r['prediction']==1 else 'FN' if r['label']==1 else 'FP' if r['prediction']==1 else 'TN'
            cats=sorted({str(x.get('category','')) for x in ev if x.get('category')})
            rows.append({'run':run,'image_id':image_id,'task_id':tid,'true_label':r['label'],'prediction':r['prediction'],
                         'outcome':error,'categories':';'.join(cats),'evidence_count':len(ev),
                         'image_label_records':len(label_by_task.get(tid,[])), 'reasoning_review_records':len(reason_by_task.get(tid,[]))})
            count[error]+=1
            for cat in cats:count['category_'+cat]+=1
        summary.append({'run':run,'matched':sum(count[x] for x in ('TP','TN','FP','FN')),
                        **{x:count[x] for x in ('TP','TN','FP','FN')},
                        **{f'V{i}':count[f'category_V{i}'] for i in range(1,8)}})
    return rows,summary

def export(run_names,folder):
    rows,summary=analyze(run_names)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    for name,data in [('annotation_prediction_join.csv',rows),('annotation_summary.csv',summary)]:
        with (folder/name).open('w',encoding='utf-8-sig',newline='') as f:
            if data:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    return rows,summary
