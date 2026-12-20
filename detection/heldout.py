"""Shared strict separation and frozen-run sample recovery."""
import json
from .benchmark import OUT, read_jsonl

def keys(rows, field):
    return {str(r[field]) for r in rows if r.get(field) is not None and str(r[field]).strip()}

def conflicts(profile, samples):
    if not profile.get('development_image_ids') or 'development_paper_ids' not in profile:
        raise ValueError('旧版 Profile 缺少来源记录，请重新生成。')
    return (set(map(str,profile['development_image_ids'])) & keys(samples,'image_id'),
            set(map(str,profile['development_paper_ids'])) & keys(samples,'paper_id'))

def exclusion_report(rows, targets):
    ids,papers=keys(targets,'image_id'),keys(targets,'paper_id')
    counts=dict(image_overlap=0,paper_overlap=0,missing_id=0,retained=0)
    remaining=[]
    for r in rows:
        if not r.get('image_id') or not r.get('paper_id'):counts['missing_id']+=1
        elif str(r['image_id']) in ids:counts['image_overlap']+=1
        elif str(r['paper_id']) in papers:counts['paper_overlap']+=1
        else:remaining.append(r);counts['retained']+=1
    return remaining,counts

def eligible(rows, targets):
    if not targets or any(not r.get('paper_id') or not r.get('image_id') for r in targets):
        raise ValueError('目标样本为空或缺少论文/图片 ID，无法安全隔离。')
    return exclusion_report(rows,targets)[0]

def evaluation_audit(profile,samples,mode):
    if mode not in ('strict','exploration'):raise ValueError('Unknown evaluation mode')
    if mode=='exploration' and any(r.get('dataset')!='A' for r in samples):
        raise ValueError('开发探索仅允许 Dataset A')
    overlap,papers=conflicts(profile,samples) if profile else (set(),set())
    missing=sum(not r.get('image_id') or not r.get('paper_id') or str(r.get('paper_id')).startswith('b_unknown_') for r in samples)
    if mode=='strict' and profile and (overlap or papers or missing or profile.get('development_missing_paper_count',0) or not profile.get('development_paper_ids')):
        raise ValueError(f'严格评估禁止重叠或缺失来源：{len(overlap)} 图片，{len(papers)} 论文，{missing} 缺失')
    return dict(mode=mode,overlap_images=len(overlap),overlap_papers=len(papers),missing_source=missing,independent_claim_allowed=False if mode=='exploration' else None)

def run_samples(folder):
    conf=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    if conf.get('sample_set_id'):
        from .sample_manager import samples_for
        return samples_for(conf['sample_set_id'])
    ids=list(map(str,conf['image_ids']))
    index={str(r['image_id']):r for r in read_jsonl(OUT/'dataset_a_split.jsonl')}
    for r in read_jsonl(folder/'predictions.jsonl'):
        if r.get('image_id') and str(r['image_id']) not in index:index[str(r['image_id'])]=r
    if not ids or any(i not in index for i in ids):raise ValueError('无法恢复完整实验样本清单')
    return [index[i] for i in ids]

def development_rows():
    from .annotation_evidence_stats import annotated_dataset
    rows,_=annotated_dataset()
    return [r for r in rows if str(r.get('split','')).lower() in ('dev','development','train')]
