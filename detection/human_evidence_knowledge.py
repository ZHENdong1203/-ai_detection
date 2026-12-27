"""Human annotation rubric + conservative external-development focus profile.

Source-level isolation is required before using any annotation-derived signal.
No per-image annotation, class label, class frequency, free text, or source
identity enters the inference prompts. The static rubric is always available.
"""
from collections import Counter, defaultdict
from . import annotation_workflow as aw, v7, sample_manager as sm
from .agreement import REVIEWERS
from .benchmark import OUT, read_jsonl
from .evidence_profile import CHECKS

VERSION = 'v82_human_evidence_v1'
KEYS = ('image_id','paper_id','candidate_id','image_sha256')
MIN_DUAL = 5
TOOL_MAP = {
    'V1': 'VLM visual inspection only; no OCR tool. Do not infer spelling from texture.',
    'V2': 'structure may corroborate alignment, not module correctness.',
    'V3': 'VLM traces endpoints; structure measures straight lines, not graph connectivity.',
    'V4': 'VLM checks label-function consistency; use caption/context only when supplied.',
    'V5': 'color and texture may corroborate style; style is not provenance.',
    'V6': 'VLM traces flow and topology; structure is only a geometric proxy.',
    'V7': 'color and texture may corroborate artifacts; compression/scale can also cause them.',
}
RUBRIC = {v: {'name': aw.CATEGORIES[v], 'check': CHECKS[v], 'tool': TOOL_MAP[v]} for v in aw.CATEGORIES}
STATUS = ('present','absent','uncertain','not_assessed')

def _source(row):
    return {k: str(row[k]) if row.get(k) else None for k in KEYS}

def _valid_source(r):
    return bool(r.get('image_id') and r.get('paper_id') and not str(r['paper_id']).startswith('b_unknown_'))

def _overlap(sources, targets):
    return {k: len({str(r[k]) for r in sources if r.get(k)} &
                   {str(r[k]) for r in targets if r.get(k)}) for k in KEYS}

def _seal(obj):
    return {**obj, 'profile_sha256': v7.digest(obj)}

def disabled_profile():
    """Standalone no-human-evidence runs need no annotation files at all."""
    return _seal({'version':VERSION,'rubric_sha256':v7.digest(RUBRIC),
        'mode':'disabled','sources':[],'source_count':0,
        'dual_anomaly_count':{k:0 for k in RUBRIC},'focused_dimensions':[],
        'audit':{'annotation_files_read':False},'note':'Human evidence disabled; no annotation-derived input or rubric supplied to the model.'})

def validate(profile, targets):
    if profile.get('version') != VERSION or profile.get('rubric_sha256') != v7.digest(RUBRIC) or \
        profile.get('profile_sha256') != v7.digest({k:v for k,v in profile.items() if k!='profile_sha256'}):
        raise ValueError('人工证据 Profile 完整性/版本不匹配')
    sources=profile['sources']
    if any(not _valid_source(r) or not v7.HASH.fullmatch(str(r.get('image_sha256',''))) for r in sources):
        raise ValueError('人工证据 Profile 存在来源缺失')
    if any(not _valid_source(r) or not v7.HASH.fullmatch(str(r.get('image_sha256',''))) for r in targets):
        raise ValueError('目标样本来源不完整')
    overlap=_overlap(sources,targets)
    if any(overlap.values()):raise ValueError('人工标注证据来源与目标集重叠：'+str(overlap))
    if profile['focused_dimensions'] != [k for k in RUBRIC if profile['dual_anomaly_count'][k]>=MIN_DUAL]:
        raise ValueError('人工证据 Profile 优先检查维度不一致')
    if profile['source_count']!=len({r['image_sha256'] for r in sources}) or any(not 0<=n<=profile['source_count'] for n in profile['dual_anomaly_count'].values()):
        raise ValueError('人工证据 Profile 计数不一致')
    return overlap

def build(targets, dataset_path=None):
    """Compile only jointly completed development annotations disjoint from ALL
    target A images (not just the current outer fold). Hash real source bytes.
    Never use ground truth, guesses/strength/support labels, locations or notes.
    A/B reuse the exact frozen profile. Fail on duplicate conflicting source IDs.
    """
    path=dataset_path or OUT/'dataset_a_split.jsonl'
    from pathlib import Path
    path=Path(path)
    counts=Counter()
    joint=defaultdict(set); evidence=defaultdict(set)
    for r in aw.records('image_labels'):
        if r.get('status')=='completed' and r.get('reviewer') in REVIEWERS and not r.get('deleted'):
            joint[str(r.get('task_id'))].add(r['reviewer'])
    for r in aw.records('visual_evidence'):
        if r.get('reviewer') in REVIEWERS and r.get('category') in RUBRIC and r.get('evidence_type')=='anomaly' and not r.get('deleted'):
            evidence[str(r.get('task_id')),r['reviewer']].add(r['category'])
    counts['joint_completed_tasks']=sum(set(REVIEWERS)<=v for v in joint.values())
    all_rows=read_jsonl(path) if path.is_file() else []
    counts['dataset_missing']=int(not path.is_file())
    index={}
    for row in all_rows:
        i=str(row.get('image_id') or '')
        if not i:continue
        if i in index and _source(row)!=_source(index[i]):raise ValueError('标注数据有冲突的 image_id: '+i)
        index[i]=row
    candidates=[]
    for row in sorted(index.values(),key=lambda r:str(r['image_id'])):
        task=aw.task_id(str(row['image_id']))
        if not set(REVIEWERS)<=joint.get(task,set()):continue
        counts['matched_joint_images']+=1
        if str(row.get('split','')).lower() not in ('dev','development','train') or row.get('dataset')!='A':
            counts['not_development']+=1;continue
        if not _valid_source(row):counts['missing_source']+=1;continue
        direct_overlap=any(_overlap([row],targets).values())
        if direct_overlap:counts['overlapping_source']+=1
        p=aw.resolve_image(row.get('image_path'))
        if p is None:counts['missing_image']+=1;continue
        try:sha=sm.image_sha256(p)
        except OSError:counts['missing_image']+=1;continue
        if row.get('image_sha256') and row['image_sha256']!=sha:
            counts['hash_mismatch']+=1;continue
        source={**_source(row),'image_sha256':sha}
        candidates.append((source,task,direct_overlap))
    # Merge linked source IDs, candidates and byte-identical files. Include
    # recorded metadata of all dataset rows as bridges, even excluded rows.
    sources=[s for s,_,_ in candidates]
    metadata=[_source(r) for r in index.values() if _valid_source(r)]
    combined=[*targets,*sources,*metadata]
    groups=v7.group_ids(combined)
    blocked=set(groups[:len(targets)])
    kept=[];dual=Counter();seen_hashes=set()
    for (src,task,direct_overlap),group in zip(candidates,groups[len(targets):]):
        if direct_overlap:continue
        if group in blocked or any(_overlap([src],targets).values()):
            counts['overlapping_group_or_hash']+=1;continue
        kept.append(src) # retain all aliases for future B overlap checks
        if src['image_sha256'] in seen_hashes:
            counts['duplicate_source_bytes']+=1;continue
        seen_hashes.add(src['image_sha256'])
        concordant=set.intersection(*(evidence[task,r] for r in REVIEWERS))
        dual.update(concordant)
    kept.sort(key=lambda x:x['image_id'])
    p=_seal({'version':VERSION,'rubric_sha256':v7.digest(RUBRIC),
        'mode':'isolated_annotation_profile' if kept else 'rubric_only',
        'sources':kept,'source_count':len(seen_hashes),
        'dual_anomaly_count':{k:dual[k] for k in RUBRIC},
        'focused_dimensions':[k for k in RUBRIC if dual[k]>=MIN_DUAL],
        'audit':dict(counts),'note':'Counts mean concordantly recorded anomalies, not absence, class prior, prevalence, or accuracy.'})
    validate(p,targets)
    return p

def guidance(profile):
    focused=set(profile['focused_dimensions'])
    lines=['Human-annotated evidence taxonomy (general inspection rubric, not evidence about this image).']
    for k,d in RUBRIC.items():
        lines.append(f'{k}: {d["check"]} {d["tool"]}' + (' Give this category an additional location-specific check.' if k in focused else ''))
    lines.append('Use both counterevidence and alternative explanations. Anomalies are not proof of AI; regularity is not proof of Human. Different categories may describe the same physical observation; do not double count. Never invent observations or measurements.')
    return '\n'.join(lines)

def parse_needs(obj):
    needs=obj.get('evidence_needs',[])
    if not isinstance(needs,list) or any(not isinstance(x,str) or x not in RUBRIC for x in needs) or len(set(needs))!=len(needs):
        raise ValueError('invalid human evidence planning dimensions')
    return needs

def parse_observations(obj):
    """Missing/unknown checks are not negative evidence; explicit observations
    only. Missing field is a protocol error; omitted categories are unassessed."""
    values=obj.get('evidence_checks')
    if not isinstance(values,dict) or not set(values)<=set(RUBRIC):
        raise ValueError('invalid evidence_checks')
    out={}
    for k in RUBRIC:
        v=values.get(k,{'status':'not_assessed','observation':'','location':''})
        if (not isinstance(v,dict) or v.get('status') not in STATUS or
            any(not isinstance(v.get(f,''),str) for f in ('observation','location')) or
            (v.get('status') in ('present','absent') and not v.get('observation','').strip())):
            raise ValueError('invalid evidence check: '+k)
        out[k]={'status':v['status'],'observation':v.get('observation','')[:500],'location':v.get('location','')[:200]}
    return out


def posthoc_positive_audit(rows):
    """Evaluate evidence detection AFTER inference, never inside the runner.
    Only jointly recorded anomaly positives are known. Missing manual
    annotation does not establish absence, so specificity/F1/kappa are not
    estimated from sparse evidence logs. No model call, no prediction changes.
    """
    joint=defaultdict(set); ev=defaultdict(set)
    for r in aw.records('image_labels'):
        if r.get('status')=='completed' and r.get('reviewer') in REVIEWERS and not r.get('deleted'):
            joint[str(r.get('task_id'))].add(r['reviewer'])
    for r in aw.records('visual_evidence'):
        if r.get('reviewer') in REVIEWERS and r.get('category') in RUBRIC and r.get('evidence_type')=='anomaly' and not r.get('deleted'):
            ev[str(r.get('task_id')),r['reviewer']].add(r['category'])
    stats={(phase,k):Counter() for phase in ('planner_checks','review_checks') for k in RUBRIC}
    matched=0
    seen=set()
    for row in rows:
        iid=str(row.get('image_id') or '')
        if not iid or iid in seen or row.get('status')!='ok':continue
        seen.add(iid);task=aw.task_id(iid)
        if not set(REVIEWERS)<=joint.get(task,set()):continue
        matched+=1
        positive=set.intersection(*(ev[task,r] for r in REVIEWERS))
        checks=row.get('agent_trace',{}).get('human_evidence',{})
        for phase in ('planner_checks','review_checks'):
            for k in positive:
                status=checks.get(phase,{}).get(k,{}).get('status','not_assessed')
                stats[phase,k][status if status in STATUS else 'not_assessed']+=1
    report=[]
    for (phase,k),c in stats.items():
        n=sum(c.values()); assessed=c['present']+c['absent']+c['uncertain']
        report.append({'stage':phase,'dimension':k,'name':RUBRIC[k]['name'],
                       'human_dual_positive':n,**{status:c[status] for status in STATUS},
                       'positive_match_all':c['present']/n if n else None,
                       'positive_match_assessed':c['present']/assessed if assessed else None,
                       'assessment_coverage':assessed/n if n else None})
    return {'matched_joint_images':matched,'rows':report,'note':'Post-hoc positive-only agreement; missing human marks are unknown, not negatives. Never use this audit to modify evaluated predictions.'}
