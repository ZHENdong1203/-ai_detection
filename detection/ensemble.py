import argparse, json, csv
from pathlib import Path
from collections import Counter

def load(path):
    rows = [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    out = {r['image_id']:r for r in rows}
    if len(out)!=len(rows): raise ValueError(f'Duplicate image_id: {path}')
    return out

def run(root, output):
    output.mkdir(parents=True,exist_ok=True)
    results=[]
    for mode,a,b in [('image','gpt_image_only','qwen_image_only'),('context','gpt_caption_context','qwen_caption_context')]:
        A,B=[load(root/n/'predictions.jsonl') for n in (a,b)]
        if A.keys()!=B.keys(): raise ValueError('Image IDs differ')
        rows=[]
        for k,x in A.items():
            y=B[k]
            if x['label']!=y['label'] or x['candidate_id']!=y['candidate_id']: raise ValueError(f'Mismatch: {k}')
            if x['status']!='ok' or y['status']!='ok': continue
            p,q=x['prediction'],y['prediction']; c,d=x['confidence'],y['confidence']
            if p not in (0,1) or q not in (0,1) or not (0<=c<=1 and 0<=d<=1): raise ValueError(f'Invalid prediction: {k}')
            s,t=(c if p else 1-c),(d if q else 1-d)
            rows.append(dict(image_id=k,label=x['label'],gpt=p,qwen=q,gpt_score=s,qwen_score=t,OR=int(bool(p or q)),AND=int(bool(p and q)),equal=int((s+t)/2>=.5),weighted=int(.7*s+.3*t>=.5)))
        print(mode,'total',len(A),'valid',len(rows),'models',Counter(x.get('model') for x in A.values()),Counter(x.get('model') for x in B.values()))
        with (output/f'{mode}_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        for method in ['gpt','qwen','OR','AND','equal','weighted']:
            c=Counter((r['label'],r[method]) for r in rows);tn,fp,fn,tp=[c[k] for k in [(0,0),(0,1),(1,0),(1,1)]]
            div=lambda a,b:a/b if b else 0
            r=dict(mode=mode,method=method,n=len(rows),excluded=len(A)-len(rows),TN=tn,FP=fp,FN=fn,TP=tp,accuracy=div(tn+tp,len(rows)),recall=div(tp,tp+fn),precision=div(tp,tp+fp) if tp+fp else None,ai_f1=div(2*tp,2*tp+fp+fn),macro_f1=(div(2*tp,2*tp+fp+fn)+div(2*tn,2*tn+fp+fn))/2,balanced_accuracy=(div(tp,tp+fn)+div(tn,tn+fp))/2,fpr=div(fp,fp+tn));results.append(r);print(r)
    with (output/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,default=Path('data/detection/runs'));p.add_argument('--output',type=Path,default=Path('data/detection/ensemble'));a=p.parse_args();run(a.runs,a.output)
