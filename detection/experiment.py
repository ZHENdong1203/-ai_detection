"""Resumable experiment runner, evaluation and error export."""
import csv,json,math,time
from pathlib import Path
from collections import defaultdict
from .benchmark import OUT,read_jsonl,write_jsonl
from .baseline import detect,model_settings,PROMPT_VERSION,PROMPT_HASH


def run(samples,provider,input_mode,run_name,progress=None):
    if not run_name or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for ch in run_name):
        raise ValueError('Run name must contain only letters, numbers, underscores, hyphens or periods')
    folder=OUT/'runs'/run_name;folder.mkdir(parents=True,exist_ok=True)
    predictions=folder/'predictions.jsonl'
    config={'provider':provider,'input_mode':input_mode,'model':model_settings(provider)[2],
            'image_ids':sorted(r['image_id'] for r in samples),
            'prompt_version':PROMPT_VERSION,'prompt_hash':PROMPT_HASH}
    config_path=folder/'config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8'))!=config:
        raise ValueError('Existing run name has different settings or sample IDs. Choose a new run name.')
    config_path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    previous={r['image_id']:r for r in read_jsonl(predictions) if r.get('status')=='ok'}
    for i,sample in enumerate(samples):
        if sample['image_id'] not in previous:
            try:
                t=time.monotonic();result=detect(sample,provider,input_mode)
                row={**sample,**result,'status':'ok','latency_s':round(time.monotonic()-t,2)}
                previous[sample['image_id']]=row
            except Exception as exc:
                row={**sample,'status':'error','error':str(exc)[:1000]}
            with predictions.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        if progress:progress(i+1,len(samples))
    results=[previous[s['image_id']] for s in samples if s['image_id'] in previous]
    metrics=evaluate(results)
    (folder/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    with (folder/'errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['image_id','paper_id','candidate_id','label','prediction','generator','mode','reasoning','image_path'])
        writer.writeheader()
        for r in results:
            if r['label']!=r['prediction']:writer.writerow({k:r.get(k) for k in writer.fieldnames})
    return results,metrics,folder


def _auc_rank(pairs):
    """AUROC by average ranks, correctly handling tied scores."""
    pairs=sorted(pairs,key=lambda x:x[0])
    pos=sum(label==1 for _,label in pairs);neg=len(pairs)-pos
    if not pos or not neg:return None
    rank_sum=0.0;i=0
    while i<len(pairs):
        j=i+1
        while j<len(pairs) and pairs[j][0]==pairs[i][0]:j+=1
        avg_rank=((i+1)+j)/2
        rank_sum+=avg_rank*sum(label==1 for _,label in pairs[i:j])
        i=j
    return round((rank_sum-pos*(pos+1)/2)/(pos*neg),4)


def evaluate(rows):
    rows=[r for r in rows if r.get('status')=='ok' and r.get('prediction') in (0,1) and r.get('label') in (0,1)]
    def scores(sub):
        tp=sum(r['label']==1 and r['prediction']==1 for r in sub)
        tn=sum(r['label']==0 and r['prediction']==0 for r in sub)
        fp=sum(r['label']==0 and r['prediction']==1 for r in sub)
        fn=sum(r['label']==1 and r['prediction']==0 for r in sub)
        div=lambda a,b:round(a/b,4) if b else None
        precision=div(tp,tp+fp);recall=div(tp,tp+fn)
        f1=div(2*tp,2*tp+fp+fn)
        human_recall=div(tn,tn+fp)
        human_fpr=div(fp,fp+tn)
        bal=round((recall+human_recall)/2,4) if recall is not None and human_recall is not None else None
        human_precision=div(tn,tn+fn)
        human_f1=div(2*tn,2*tn+fp+fn)
        macro_f1=round((f1+human_f1)/2,4) if f1 is not None and human_f1 is not None else None
        auc_pairs=[]
        for r in sub:
            try:
                conf=float(r['confidence'])
                if not math.isfinite(conf) or not 0<=conf<=1:continue
                # confidence refers to predicted class, NOT necessarily AI.
                ai_score=conf if r['prediction']==1 else 1-conf
                auc_pairs.append((ai_score,r['label']))
            except (KeyError,TypeError,ValueError):continue
        auc=_auc_rank(auc_pairs) if len(auc_pairs)==len(sub) else None
        return {'n':len(sub),'human':tn+fp,'ai':tp+fn,'accuracy':div(tp+tn,len(sub)),
                'precision_ai':precision,'recall_ai':recall,'f1_ai':f1,
                'precision_human':human_precision,'recall_human':human_recall,'f1_human':human_f1,
                'macro_f1':macro_f1,'specificity_human':human_recall,'human_fpr':human_fpr,
                'balanced_accuracy':bal,'auroc':auc,'tp':tp,'tn':tn,'fp':fp,'fn':fn}
    groups=defaultdict(list)
    for r in rows:
        if r['label']==1:
            groups['generator:'+str(r.get('generator'))].append(r)
            groups['mode:'+str(r.get('mode'))].append(r)
            groups['combination:'+str(r.get('generator'))+'/'+str(r.get('mode'))].append(r)
    # Each group contains AI samples only; use detection rate (AI recall).
    # Accuracy/precision/AUROC of AI-only subsets are not valid two-class comparisons.
    by_group={}
    for key,sub in sorted(groups.items()):
        v=scores(sub)
        by_group[key]={'n_ai':len(sub),'detected_ai':v['tp'],'missed_ai':v['fn'],
                       'ai_recall':v['recall_ai'],'ai_miss_rate':div_safe(v['fn'],len(sub))}
    return {'overall':scores(rows),'by_group':by_group,
            'group_note':'Generator/mode groups contain only AI images; report AI recall, not binary accuracy.',
            'auroc_note':'AUROC uses self-reported confidence converted to an AI score; uncalibrated, exploratory only.'}


def div_safe(a,b):
    return round(a/b,4) if b else None
