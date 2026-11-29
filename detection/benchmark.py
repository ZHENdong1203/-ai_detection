"""Build reproducible benchmark from existing append-only project JSONL files."""
import hashlib, json, random
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=DATA/'detection'


def read_jsonl(path):
    path=Path(path)
    if not path.exists(): return []
    result=[]
    for n,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        if line.strip():
            try: result.append(json.loads(line))
            except json.JSONDecodeError as exc: raise ValueError(f'{path}:{n}: {exc}') from exc
    return result


def write_jsonl(path,items):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for item in items: f.write(json.dumps(item,ensure_ascii=False)+'\n')


def resolve_image(value):
    if not value:return None
    p=Path(value)
    if not p.is_absolute():p=ROOT/p
    return p.resolve() if p.is_file() else None


def stable_id(*parts):
    return hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()[:20]


def build_a(allow_unverified_human=False):
    candidates={r['candidate_id']:r for r in read_jsonl(DATA/'candidates.jsonl') if r.get('candidate_id')}
    reviews={r['candidate_id']:r for r in read_jsonl(DATA/'reviews.jsonl') if r.get('candidate_id')}
    generations={}
    for g in read_jsonl(DATA/'generations.jsonl'):
        if g.get('status')!='ok':continue
        cid=g.get('candidate_id');provider=g.get('provider',g.get('model'));mode=g.get('mode','legacy')
        if cid and provider and mode and resolve_image(g.get('generated_path')):
            generations[(cid,provider,mode)]=g
    items=[];excluded=Counter()
    for cid,c in sorted(candidates.items()):
        if reviews.get(cid,{}).get('approved') is not True:continue
        try:year=int(c.get('year',9999))
        except (ValueError,TypeError):continue
        if year>2023:continue
        orig=resolve_image(c.get('image_path'))
        if orig is None:excluded['missing_original']+=1;continue
        provenance=c.get('source_label')
        human_ok=provenance=='high_confidence_human'
        # A paper figure is NOT necessarily a verified human-authored image.
        # Default to conservative provenance; users may explicitly opt into proxy labels.
        if human_ok or allow_unverified_human:
            items.append({'image_id':'human_'+stable_id(cid),'dataset':'A','label':0,
              'label_basis':'high_confidence_human' if human_ok else 'paper_original_proxy_unverified',
              'candidate_id':cid,'paper_id':c.get('paper_id') or cid,'image_path':str(orig),
              'venue':c.get('venue'),'year':year,'figure_no':c.get('figure_no'),
              'caption':c.get('caption',''),'context':c.get('figure_context') or c.get('method_context',''),
              'generator':None,'mode':None})
        else:excluded['unverified_human']+=1
        for (gcid,provider,mode),g in sorted(generations.items()):
            if gcid!=cid:continue
            p=resolve_image(g.get('generated_path'))
            items.append({'image_id':'ai_'+stable_id(cid,provider,mode),'dataset':'A','label':1,
              'label_basis':'generated_by_pipeline','candidate_id':cid,
              'paper_id':c.get('paper_id') or cid,'image_path':str(p),
              'venue':c.get('venue'),'year':year,'figure_no':c.get('figure_no'),
              'caption':c.get('caption',''),'context':c.get('figure_context') or c.get('method_context',''),
              'generator':provider,'mode':mode,'prompt':g.get('prompt','')})
    write_jsonl(OUT/'dataset_a.jsonl',items)
    return items,dict(excluded)


def load_b(path=None):
    """Optional external Dataset B: JSONL rows with image_path, label, paper_id.
    label 0/1 or Human/AI. Relative paths are relative to Dataset B manifest folder.
    No automatic assumption about label reliability.
    """
    manifest=Path(path) if path else DATA/'dataset_b'/'labels.jsonl'
    if not manifest.exists():return []
    result=[]
    for i,r in enumerate(read_jsonl(manifest)):
        label=r.get('label')
        if isinstance(label,str):label={'human':0,'ai':1}.get(label.strip().lower())
        if label not in (0,1):raise ValueError(f'Dataset B row {i+1}: label must be Human/AI or 0/1')
        p=Path(r.get('image_path',''))
        if not p.is_absolute():p=manifest.parent/p
        if not p.is_file():raise FileNotFoundError(f'Dataset B row {i+1}: {p}')
        result.append({'image_id':r.get('image_id') or 'b_'+stable_id(i,p),
           'dataset':'B','label':label,'label_basis':r.get('label_basis','manual_annotation_unverified'),
           'paper_id':r.get('paper_id') or f'b_unknown_{i}', 'image_path':str(p.resolve()),
           'caption':r.get('caption',''),'context':r.get('context',''),
           'generator':r.get('generator'),'mode':r.get('mode')})
    return result


def all_a_development(items):
    """Dataset A is exclusively for development; Dataset B is external test."""
    result=[{**r,'split':'dev'} for r in items]
    write_jsonl(OUT/'dataset_a_split.jsonl',result)
    (OUT/'split_config.json').write_text(json.dumps({'strategy':'dataset_a_all_dev','dataset_a':'dev','dataset_b':'external_test'},ensure_ascii=False,indent=2),encoding='utf-8')
    return result


def select_samples(items,split='dev',balanced=True,seed=42,max_papers=0):
    rows=[r for r in items if r.get('split', 'dev')==split]
    groups={}
    for r in rows:groups.setdefault(str(r['paper_id']),[]).append(r)
    paper_ids=sorted(groups)
    if max_papers and len(paper_ids)>max_papers:
        rng=random.Random(seed);paper_ids=sorted(rng.sample(paper_ids,max_papers))
    rows=[r for pid in paper_ids for r in groups[pid]]
    if not balanced:return rows
    # Balanced at source figure level: one deterministic AI variant per Human figure.
    by_candidate={}
    for r in rows:by_candidate.setdefault(r['candidate_id'],[]).append(r)
    result=[]
    for cid,records in sorted(by_candidate.items()):
        humans=[r for r in records if r['label']==0]
        ais=sorted((r for r in records if r['label']==1),key=lambda x:(str(x.get('generator')),str(x.get('mode'))))
        if not humans or not ais:continue
        rng=random.Random(stable_id(seed,cid));result.extend([humans[0],rng.choice(ais)])
    return result
