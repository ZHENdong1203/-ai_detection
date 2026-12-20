"""Run from project root: python -m detection.self_consistency --dry-run
Add --run to send requests. No API calls by default.
"""
import argparse, csv, hashlib, json, os, random, time, re
from pathlib import Path, PureWindowsPath
from collections import Counter, defaultdict
from .full_cohort import cohort, prepare, add_cost_fields, SNAPSHOT

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'detection'
MODES = ('image_only', 'context_aware')

def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]

def dump(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def append(path, row):
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())

def parse_with_repair(raw, parser):
    # Preserve the original parser and repair only malformed backslash escapes
    # inside the reasoning string. Never infer or change a prediction label.
    try:
        return parser(raw), 'strict'
    except Exception as original:
        pattern = r'("reasoning"\s*:\s*")((?:[^"\\]|\\[\s\S])*)(")'
        def fix(match):
            body = match.group(2)
            body = re.sub(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\',
                          lambda m: '\\\\' if m.group() == '\\' else m.group(), body)
            return match.group(1) + body + match.group(3)
        repaired = re.sub(pattern, fix, raw)
        if repaired == raw:
            raise original
        return parser(repaired), 'reasoning_escape_repair'


def recover_history(folder, history, parser):
    # Sidecar audit file: no alteration to original paid-call records or costs.
    path = folder / 'recovered.jsonl'
    recovered = read(path) if path.exists() else []
    key = lambda r: (r['image_id'], r['input_mode'], r['repeat'])
    records = {key(r): r for r in history if r['status'] == 'ok'}
    for r in recovered:
        if r.get('status') == 'ok' and key(r) not in records:
            records[key(r)] = r
    for index, r in enumerate(history, 1):
        k = key(r)
        if r.get('status') != 'parse_error' or k in records:
            continue
        try:
            parsed, method = parse_with_repair(r.get('raw_response', ''), parser)
        except Exception:
            continue
        row = dict(r, **parsed) if not any(x in r for x in parsed) else {**r, **parsed}
        row.update(status='ok', parse_method=method, recovered_from_line=index,
                   estimated_usd=0, source_estimated_usd=r.get('estimated_usd', 0))
        append(path, row); records[k] = row
        print('Recovered offline:', k, method, flush=True)
    return records


def relocate(raw):
    parts = PureWindowsPath(raw).parts if '\\' in raw else Path(raw).parts
    idx = next((i for i,p in enumerate(parts) if p.lower() == 'data'), None)
    if idx is None: raise ValueError('No data directory in image path: ' + raw)
    p = ROOT.joinpath(*parts[idx:]).resolve()
    if not p.is_relative_to(ROOT / 'data'): raise ValueError('Unsafe image path')
    return p

def select(rows, n, seed):
    # One AI variant per original, approximately balanced over generator/mode.
    rng = random.Random(seed)
    human = sorted([r for r in rows if r['label']==0], key=lambda r:r['image_id'])
    rng.shuffle(human)
    groups = defaultdict(list)
    for r in rows:
        if r['label']==1: groups[r['candidate_id']].append(r)
    human = [r for r in human if r['candidate_id'] in groups][:n]
    if len(human)!=n: raise ValueError('Not enough paired samples')
    counts=Counter(); selected=[]
    for h in human:
        opts=sorted(groups[h['candidate_id']],key=lambda r:r['image_id']); rng.shuffle(opts)
        a=min(opts,key=lambda r:counts[(r['generator'],r['mode'])]); counts[(a['generator'],a['mode'])]+=1
        selected.extend([h,a])
    return selected

def metrics(rows):
    tp=sum(y==p==1 for y,p in rows); tn=sum(y==p==0 for y,p in rows)
    fp=sum(y==0 and p==1 for y,p in rows); fn=sum(y==1 and p==0 for y,p in rows)
    d=lambda a,b:a/b if b else None
    f1=d(2*tp,2*tp+fp+fn); hf=d(2*tn,2*tn+fp+fn); rec=d(tp,tp+fn); spec=d(tn,tn+fp)
    return dict(n=len(rows),TP=tp,TN=tn,FP=fp,FN=fn,accuracy=d(tp+tn,len(rows)),ai_recall=rec,ai_precision=d(tp,tp+fp),ai_f1=f1,macro_f1=(f1+hf)/2 if f1 is not None and hf is not None else None,balanced_accuracy=(rec+spec)/2 if rec is not None and spec is not None else None,human_fpr=d(fp,fp+tn))

def export(folder, samples, records):
    results=[]; summaries=[]
    for mode in MODES:
        oldfile=DATA/'runs'/('gpt_image_only' if mode=='image_only' else 'gpt_caption_context')/'predictions.jsonl'
        old={r['image_id']:r for r in read(oldfile) if r.get('status')=='ok'} if oldfile.exists() else {}
        for s in samples:
            i=s['image_id']; rr=[records.get((i,mode,j)) for j in range(1,6)]
            if not all(rr): continue
            votes=[r['prediction'] for r in rr]; o=old.get(i)
            valid_old=o and o['label']==s['label'] and o.get('model')=='gpt-4.1' and o.get('input_mode')==mode
            results.append(dict(image_id=i,candidate_id=s['candidate_id'],label=s['label'],generator=s.get('generator'),generation_mode=s.get('mode'),input_mode=mode,**{f'round{j+1}':v for j,v in enumerate(votes)},single=votes[0],vote3=int(sum(votes[:3])>=2),vote5=int(sum(votes)>=3),agreement=max(sum(votes),5-sum(votes))/5,unanimous=int(len(set(votes))==1),original_baseline=o['prediction'] if valid_old else None))
        sub=[r for r in results if r['input_mode']==mode]
        if not sub: continue
        for method in ('single','vote3','vote5','original_baseline'):
            # Same complete five-repeat cohort; original comparison requires all old predictions.
            if method=='original_baseline' and any(r[method] is None for r in sub): continue
            m=metrics([(r['label'],r[method]) for r in sub]); summaries.append(dict(input_mode=mode,method=method,planned_n=len(samples),**m,mean_agreement=sum(r['agreement'] for r in sub)/len(sub) if sub else None,unanimous_rate=sum(r['unanimous'] for r in sub)/len(sub) if sub else None))
    for name,rows in [('metrics.csv',summaries),('votes.csv',results)]:
        if not rows:
            (folder/name).unlink(missing_ok=True)
        if rows:
            with (folder/name).open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return summaries

def main():
    p=argparse.ArgumentParser(); p.add_argument('--per-class',type=int,default=5); p.add_argument('--seed',type=int,default=42); p.add_argument('--budget',type=float,default=0.5); p.add_argument('--input-rate',type=float,default=2); p.add_argument('--output-rate',type=float,default=8); p.add_argument('--dry-run',action='store_true'); p.add_argument('--run',action='store_true'); p.add_argument('--recover-only',action='store_true'); a=p.parse_args()
    if a.seed!=42 or a.per_class!=5 or min(a.budget,a.input_rate,a.output_rate)<=0: p.error('Invalid sample size or budget/rates')
    if sum((a.run,a.dry_run,a.recover_only))>1: p.error('Choose run, dry-run or recover-only')
    from .baseline import PROMPT,PROMPT_HASH,parse_result,encode_image
    samples=cohort()
    folder=DATA/'self_consistency'/'gpt_seed42_n1040'; folder.mkdir(parents=True,exist_ok=True)
    paths={s['image_id']:relocate(s['image_path']) for s in samples}
    missing=[str(v) for v in paths.values() if not v.is_file()]
    config=dict(version=1,model='gpt-4.1',prompt_hash=PROMPT_HASH,temperature=1.0,max_tokens=512,input_rate=a.input_rate,output_rate=a.output_rate,seed=a.seed,image_ids=[s['image_id'] for s in samples],sample_hash=hashlib.sha256(json.dumps(samples,sort_keys=True).encode()).hexdigest())
    expected=dict(config); expected.pop('image_ids'); expected.pop('sample_hash')
    config,oldcost=prepare(folder,samples,DATA/'self_consistency'/'gpt_seed42_n160',expected,range(1,6),'repeat',config)
    print('Samples:',len(samples),'planned calls:',len(samples)*10,'missing images:',len(missing),'folder:',folder)
    print('AI strata:',Counter((s.get('generator'),s.get('mode')) for s in samples if s['label']==1))
    log=folder/'calls.jsonl'; history=read(log) if log.exists() else []
    if a.recover_only:
        records=recover_history(folder,history,parse_result)
        export(folder,samples,records)
        spent=sum(r.get('estimated_usd',0) for r in history)
        dump(folder/'cost.json',dict(estimated_usd=spent,successful_calls=len(records),planned_calls=len(samples)*10,input_rate=a.input_rate,output_rate=a.output_rate,paid_records=len(history)))
        add_cost_fields(folder,oldcost)
        print('Offline recovery:',len(records),'/',len(samples)*10,'estimated USD:',round(spent,4),'No API calls.')
        return
    if missing:
        print('\n'.join(missing[:10])); return
    if not a.run: print('Dry run: no API calls.'); return
    from PIL import Image
    for path in paths.values():
        with Image.open(path) as im: im.verify()
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT/'.env',override=True,encoding='utf-8-sig')
    client=OpenAI(api_key=os.environ['OPENAI_API_KEY'],base_url='https://api.openai.com/v1',max_retries=0,timeout=120)
    log=folder/'calls.jsonl'; history=read(log) if log.exists() else []
    if any(r.get('status') in ('unknown_usage','model_mismatch') for r in history): raise SystemExit('A prior request has unknown billing. Inspect calls.jsonl and API usage before continuing; use a fresh run only if needed.')
    records=recover_history(folder,history,parse_result)
    failures=Counter((r['image_id'],r['input_mode'],r['repeat']) for r in history if r['status']=='parse_error')
    spent=sum(r.get('estimated_usd',0) for r in history)
    # Conservative allowance, not a provider-enforced spending limit.
    reserve=(12000*a.input_rate+512*a.output_rate)/1e6
    try:
        for s in samples:
            for mode in MODES:
                text=PROMPT
                if mode=='context_aware': text+='\n\nFigure caption:\n'+str(s.get('caption') or '')[:3000]+'\n\nPaper context:\n'+str(s.get('context') or '')[:6000]
                for j in range(1,6):
                    k=(s['image_id'],mode,j)
                    if k in records: continue
                    if failures[k]>=3:
                        print('Skipped after 3 failed parses:',k,flush=True); continue
                    if spent-oldcost+reserve>a.budget: print('Estimated budget guard reached:',spent); return
                    row=dict(image_id=k[0],input_mode=mode,repeat=j,model='gpt-4.1'); t=time.monotonic()
                    try:
                        response=client.chat.completions.create(model=SNAPSHOT,temperature=1.0,max_tokens=512,messages=[{'role':'user','content':[{'type':'text','text':text},{'type':'image_url','image_url':{'url':encode_image(paths[k[0]])}}]}])
                    except Exception as exc:
                        # Do not log exception text (may contain credentials). Stop instead of retrying.
                        append(log,{**row,'status':'unknown_usage','error_type':type(exc).__name__,'estimated_usd':0}); print('Request stopped:',type(exc).__name__); return
                    usage=response.usage
                    if usage is None:
                        append(log,{**row,'status':'unknown_usage','estimated_usd':0}); return
                    cost=(usage.prompt_tokens*a.input_rate+usage.completion_tokens*a.output_rate)/1e6; spent+=cost
                    row.update(prompt_tokens=usage.prompt_tokens,completion_tokens=usage.completion_tokens,estimated_usd=cost,latency_s=round(time.monotonic()-t,2),raw_response=response.choices[0].message.content or '',returned_model=response.model)
                    if response.model!=SNAPSHOT:
                        append(log,dict(row,status='model_mismatch')); print('Unexpected model snapshot; stopped'); return
                    try:
                        parsed, method=parse_with_repair(row['raw_response'],parse_result)
                        row.update(parsed,parse_method=method,status='ok')
                    except Exception as exc:
                        row.update(status='parse_error',error_type=type(exc).__name__)
                        failures[k]+=1
                    append(log,row)
                    if row['status']=='ok': records[k]=row
                    print(f'{len(records)}/{len(samples)*10} {mode} repeat={j} {row["status"]} estimated total=${spent:.4f} new=${spent-oldcost:.4f}',flush=True)
                    if row['status']!='ok': print('Parse error recorded; continuing other slots. Rerun for eligible missing slots.')
    finally:
        export(folder,samples,records); dump(folder/'cost.json',dict(estimated_usd=spent,successful_calls=len(records),planned_calls=len(samples)*10,input_rate=a.input_rate,output_rate=a.output_rate,paid_records=len(read(log)) if log.exists() else 0,recovered_calls=sum('recovered_from_line' in r for r in records.values()))); add_cost_fields(folder,oldcost); print('Results:',folder,'estimated total USD:',round(spent,4),'new estimated USD:',round(spent-oldcost,4))

if __name__=='__main__': main()
