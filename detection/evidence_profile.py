"""Offline, auditable human-evidence profile. Never passes per-image annotations to VLM."""
import json, hashlib
from collections import defaultdict, Counter
from pathlib import Path
from .annotation_workflow import records, task_id, CATEGORIES
from .benchmark import OUT, read_jsonl

PROFILE_DIR = OUT / 'evidence_profiles'
ROLE_MAP={'V1':'visual','V2':'visual','V3':'structure','V4':'semantic','V5':'visual','V6':'structure','V7':'visual'}
CHECKS={
 'V1':'Inspect exact text legibility, spelling, and typography; distinguish low resolution from malformed text.',
 'V2':'Inspect spacing, alignment, overlap and module placement.',
 'V3':'Trace arrow endpoints and connection continuity; report specific locations.',
 'V4':'Check whether labels match component functions and nearby terminology.',
 'V5':'Describe visual style without equating polish with human authorship.',
 'V6':'Trace end-to-end architecture flow and missing or inconsistent topology.',
 'V7':'Check warped graphics, blending artifacts and inconsistent rendering.'}

def _label(v):
    if isinstance(v,bool): return int(v)
    if isinstance(v,int) and v in (0,1):return v
    s=str(v).strip().lower()
    return {'ai':1,'human':0,'1':1,'0':0}.get(s)

def build_profile(allowed_image_ids, version='v1', min_count=5):
    """Only IDs explicitly designated for method development are eligible."""
    if not version or not all(c.isalnum() or c in '_-' for c in version):raise ValueError('Invalid profile version')
    ids={str(x) for x in allowed_image_ids}
    if not ids:raise ValueError('No approved development image IDs')
    dataset={str(r['image_id']):r for r in read_jsonl(OUT/'dataset_a_split.jsonl') if str(r.get('image_id')) in ids}
    if not dataset:raise ValueError('No matching Dataset A records')
    if any(str(r.get('split','')).lower() not in ('dev','development','train') for r in dataset.values()):raise ValueError('Profile requires development split')
    from .agreement import paired_labels, REVIEWERS
    pairs=paired_labels()
    dataset={i:r for i,r in dataset.items() if all(k in pairs.get(task_id(i),{}) for k in REVIEWERS)}
    if not dataset:raise ValueError('No jointly annotated development images')
    ev_by_task=defaultdict(list)
    for e in records('visual_evidence'):
        if e.get('reviewer') in REVIEWERS and e.get('evidence_type')=='anomaly' and e.get('category') in CATEGORIES:
            ev_by_task[str(e.get('task_id'))].append(e)
    stats={v:{'AI':Counter(),'Human':Counter()} for v in CATEGORIES}
    n=Counter();matched=0; consensus=Counter(); union=Counter()
    for image_id,r in dataset.items():
        label=_label(r.get('label'))
        if label is None:continue
        group='AI' if label else 'Human';n[group]+=1
        evidence=ev_by_task.get(task_id(image_id),[])
        if evidence:matched+=1
        present={e['category'] for e in evidence}
        for v in present:
            union[v]+=1
            if all(any(e['category']==v and e['reviewer']==k for e in evidence) for k in REVIEWERS):consensus[v]+=1
        for v in CATEGORIES:
            stats[v][group]['observed']+=int(v in present)
    dims={}
    for v in CATEGORIES:
        ai=stats[v]['AI']['observed'];hu=stats[v]['Human']['observed']
        ar=ai/n['AI'] if n['AI'] else None;hr=hu/n['Human'] if n['Human'] else None
        dims[v]={'name':CATEGORIES[v],'agent':ROLE_MAP[v], 'check':CHECKS[v],
                 'ai_observed':ai,'human_observed':hu,'ai_rate':ar,'human_rate':hr,
                 'rate_difference':ar-hr if ar is not None and hr is not None else None,
                 'dual_support':consensus[v],'any_support':union[v], 'priority': 'focused' if consensus[v]>=min_count else 'standard', 'descriptive_only':True}
    digest=hashlib.sha256('\n'.join(sorted(dataset)).encode()).hexdigest()
    profile={'version':version,'source':'development_annotations_only','image_count':sum(n.values()),
             'matched_with_anomaly':matched,'ai_count':n['AI'],'human_count':n['Human'],
             'development_missing_paper_count':sum(not r.get('paper_id') for r in dataset.values()),'development_image_ids':sorted(dataset),'development_paper_ids':sorted({str(r['paper_id']) for r in dataset.values() if r.get('paper_id')}),'image_id_set_sha256':digest,'selection_note':'Purposeful annotation sample; rates are not population estimates.',
             'dimensions':dims,'policy':'No ground truth, labels, or per-image human annotations may be included in inference prompts.'}
    PROFILE_DIR.mkdir(parents=True,exist_ok=True)
    target=PROFILE_DIR/f'{version}.json'
    if target.exists():raise FileExistsError(f'Profile {version} exists; choose a new version')
    target.write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding='utf-8')
    return profile,target

def load_profile(version):
    if not version or '/' in version or '\\' in version or version.startswith('.'):
        raise ValueError('Invalid profile version')
    p=PROFILE_DIR/f'{version}.json'
    return json.loads(p.read_text(encoding='utf-8'))

def profile_hash(profile):return hashlib.sha256(json.dumps(profile,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]

def guidance(profile,role):
    selected=[(v,d) for v,d in profile['dimensions'].items() if d['agent']==role]
    return ('Human-evidence-informed inspection checklist (not image-specific labels; no empirical class priors):\n'
            +'\n'.join(f'{v}: {d["check"]}'+(' Perform an additional independent location-specific verification.' if d.get('priority')=='focused' else '') for v,d in selected)
            +'\nReport verifiable image observations. Do not assume anomalies imply AI or regularity implies Human.')
