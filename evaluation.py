"""Frozen, image-only single-model Qwen baseline evaluation."""
import base64
import hashlib
import io
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageOps
import pipeline as core

PROMPT='''Classify the attached scientific architecture diagram by its visual origin.
Choose human for a human-created diagram, or ai for an AI-generated diagram.
Use only visible evidence. Do not infer origin from the research subject or assume that polished diagrams are AI-generated.
Return only a JSON object: {"label":"human" or "ai","confidence":number between 0 and 1,"reason":"brief explanation of visible evidence"}.
Confidence means your confidence in the chosen label, not a calibrated probability.'''


def image_bytes(path):
    # Strip metadata and use the same encoding and size policy for both classes.
    with Image.open(path) as image:
        image=ImageOps.exif_transpose(image).convert('RGB')
        image.thumbnail((1536,1536))
        output=io.BytesIO();image.save(output,format='PNG')
    return output.getvalue()


def dataset():
    candidates=core.unique_rows(core.CANDIDATES,'candidate_id')
    reviews=core.unique_rows(core.REVIEWS,'candidate_id')
    items={}
    for cid,c in candidates.items():
        if c['year'] in (2021,2022) and reviews.get(cid,{}).get('approved') is True:
            items[cid]=dict(sample_id=cid,label='human',image_path=c['image_path'],paper_id=c['paper_id'],candidate_id=cid,year=c['year'],venue=c['venue'])
    generated={(g['candidate_id'],g['model']):g for g in core.read_jsonl(core.GENERATIONS) if g.get('status')=='ok'}
    for (cid,model),g in generated.items():
        c=candidates.get(cid)
        if c and c['year'] in (2024,2025) and reviews.get(cid,{}).get('approved') is True:
            sid=cid+'_'+model
            items[sid]=dict(sample_id=sid,label='ai',image_path=g['generated_path'],paper_id=c['paper_id'],candidate_id=cid,year=c['year'],venue=c['venue'])
    return list(items.values())


def create_run(model,base_url,per_class=0,provider="qwen"):
    samples=dataset()
    if per_class:
        rng=random.Random(42)
        groups=[[s for s in samples if s['label']==label] for label in ('human','ai')]
        for group in groups:rng.shuffle(group)
        samples=[s for group in groups for s in group[:per_class]]
    if not samples:raise ValueError('没有审核通过的图片')
    for sample in samples:
        path=core.ROOT/sample['image_path']
        sample['sha256']=hashlib.sha256(image_bytes(path)).hexdigest()
    # Identical normalized pixels with conflicting labels would invalidate this task.
    labels={}
    for s in samples:
        if s['sha256'] in labels and labels[s['sha256']]!=s['label']:
            raise ValueError('发现 Human/AI 中存在完全相同的图片，请先检查标签')
        labels[s['sha256']]=s['label']
    random.Random(42).shuffle(samples)
    folder=core.DATA/'evaluations'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True)
    config=dict(provider=provider,model=model,base_url=base_url,prompt=PROMPT,temperature=0,seed=42,
                preprocessing='RGB PNG, metadata removed, max edge 1536, no upscaling',
                created_at=datetime.now(timezone.utc).isoformat(),samples=samples)
    (folder/'run.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    return folder


def parse_prediction(raw):
    text=raw.strip()
    if text.startswith('```'):
        text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
    value=json.loads(text)
    if value.get('label') not in ('human','ai'):raise ValueError('label 必须是 human 或 ai')
    conf=value.get('confidence')
    if isinstance(conf,bool) or not isinstance(conf,(int,float)) or not 0<=conf<=1:raise ValueError('confidence 必须在 0–1 之间')
    if not isinstance(value.get('reason'),str):raise ValueError('缺少 reason')
    return value


def execute(folder,api_key,progress=None):
    from openai import OpenAI
    folder=Path(folder)
    config=json.loads((folder/'run.json').read_text(encoding='utf-8'))
    previous=core.unique_rows(folder/'predictions.jsonl','sample_id')
    client=OpenAI(api_key=api_key,base_url=config['base_url'],timeout=120,max_retries=0)
    total=len(config['samples'])
    for index,sample in enumerate(config['samples']):
        if sample['sample_id'] in previous:
            if progress:progress(index+1,total)
            continue
        result=dict(sample_id=sample['sample_id'],status='error')
        raw=''
        try:
            data=image_bytes(core.ROOT/sample['image_path'])
            if hashlib.sha256(data).hexdigest()!=sample['sha256']:raise ValueError('图片自创建评估后发生变化，请新建评估')
            response=client.chat.completions.create(model=config['model'],temperature=config['temperature'],max_tokens=800,
                messages=[{'role':'user','content':[{'type':'text','text':config['prompt']},
                    {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(data).decode()}}]}])
            raw=response.choices[0].message.content or ''
            result.update(parse_prediction(raw),status='ok',response_model=response.model,
                          usage=response.usage.model_dump() if response.usage else None)
        except Exception as error:
            # Do not persist exception bodies that may contain credentials/HTTP headers.
            result['error']=type(error).__name__+': '+('输出 JSON 格式无效' if raw else '调用失败或图片已变化；请检查接口、模型权限和文件')
        result['raw']=raw
        core.write_jsonl(folder/'predictions.jsonl',result)
        if progress:progress(index+1,total)


def metrics(samples,predictions):
    valid=[(s,predictions[s['sample_id']]) for s in samples if s['sample_id'] in predictions and predictions[s['sample_id']].get('status')=='ok']
    matrix={a:{b:0 for b in ('human','ai')} for a in ('human','ai')}
    for s,p in valid:matrix[s['label']][p['label']]+=1
    count=len(valid);correct=sum(matrix[k][k] for k in matrix)
    recalls={k:matrix[k][k]/sum(matrix[k].values()) if sum(matrix[k].values()) else None for k in matrix}
    per_class={}
    for k in matrix:
        tp=matrix[k][k];predicted=sum(matrix[a][k] for a in matrix);support=sum(matrix[k].values())
        precision=tp/predicted if predicted else 0
        recall=recalls[k]
        per_class[k]=dict(precision=precision,recall=recall,f1=2*precision*recall/(precision+recall) if recall is not None and precision+recall else 0,support=support)
    return dict(total=len(samples),valid=count,errors=sum(p.get('status')=='error' for p in predictions.values()),
                accuracy=correct/count if count else None,coverage=count/len(samples) if samples else 0,
                balanced_accuracy=sum(recalls.values())/2 if all(v is not None for v in recalls.values()) else None,
                macro_f1=sum(v['f1'] for v in per_class.values())/2 if all(v is not None for v in recalls.values()) else None,
                matrix=matrix,per_class=per_class)
