"""Recover exactly the historical 160-image set, or enrich an existing frozen set.
No sampling, generation, prompt inference, or overwriting an immutable manifest.
"""
import json
from pathlib import Path, PureWindowsPath
from collections import defaultdict
from . import sample_manager as sm
from sample_text import present, source_text, first, with_pdf_context, read_rows

ARCHIVE = sm.ROOT/'frozen_160'/'set_2535d5acf5bef31d472f2daa172b75f195ba82230af233c95cc1b6510a531642.json'

def read_frozen(path):
    obj=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if 'set_'+sm.digest({k:v for k,v in obj.items() if k!='sample_set_id'})!=obj.get('sample_set_id'):
        raise ValueError('冻结清单 SHA256 不匹配，不能导入。')
    sm.index_rows(obj['samples'])
    return obj

def local_image(row, root):
    """Existing original path first, else relocate the path suffix under local project data/.
    Bytes must match the archived SHA256. Never use a new image with the same generated ID.
    """
    original=row['image_path']
    p=Path(original)
    if not p.is_absolute():
        p=Path(root)/p
    if p.is_file():
        candidate=p
    else:
        parts=PureWindowsPath(original).parts if '\\' in original else Path(original).parts
        indices=[i for i,s in enumerate(parts) if s.lower()=='data']
        if not indices:
            raise FileNotFoundError(original)
        candidate=Path(root).joinpath('data',*parts[indices[-1]+1:])
    if not candidate.is_file():
        raise FileNotFoundError(str(candidate))
    if sm.image_sha256(candidate.resolve())!=row['image_sha256']:
        raise ValueError('图片 SHA256 不匹配: '+str(candidate))
    # Keep the byte-identical old manifest when its original absolute path is still valid.
    return original if Path(original).is_absolute() and Path(original).is_file() else str(candidate.resolve())

def candidate_group(rows, candidates, papers, generations, root):
    """Preserve all existing historical text. Fill blanks using shared original source only."""
    cid=rows[0].get('candidate_id')
    paper=rows[0].get('paper_id')
    number=rows[0].get('figure_no')
    if any((r.get('candidate_id'),r.get('paper_id'),r.get('figure_no'))!=(cid,paper,number) for r in rows):
        raise ValueError('同一 Candidate ID 的论文或图号存在冲突: '+str(cid))
    candidate=candidates.get(cid,{})
    if candidate and (candidate.get('paper_id')!=paper or str(candidate.get('figure_no'))!=str(number)):
        raise ValueError('本地候选图论文或图号不匹配: '+str(cid))
    caption_set={r['caption'] for r in rows if present(r.get('caption'))}
    context_set={r['context'] for r in rows if present(r.get('context'))}
    if len(caption_set)>1 or len(context_set)>1:
        raise ValueError('冻结样本中的原文存在冲突，请人工核对: '+str(cid))
    cap=next(iter(caption_set),'')
    ctx=next(iter(context_set),'')
    cap_source='frozen_original' if cap else 'missing'
    ctx_source='frozen_original' if ctx else 'missing'
    if not cap:
        cap=first(candidate.get('caption'))
        if cap: cap_source='local_candidate'
    if not ctx:
        text=source_text(candidate)
        if text['context']:
            ctx=text['context']; ctx_source='local_candidate:'+text['context_source']
    if not ctx or not cap:
        # Generation records with verified source identity may contain original text snapshots.
        snapshots=[g for g in generations.get(cid,[]) if g.get('paper_id')==paper and str(g.get('figure_no'))==str(number)]
        for k in ('caption','context'):
            values={source_text(g)[k] for g in snapshots if present(source_text(g)[k])}
            if len(values)==1:
                if k=='caption' and not cap: cap=next(iter(values));cap_source='original_paper_snapshot'
                if k=='context' and not ctx: ctx=next(iter(values));ctx_source='original_paper_snapshot'
    if not ctx:
        base={**rows[0],**candidate,'caption':cap,'context':''}
        # Crawler stores all PDF files at this paper_id/year path; usable even if local ledger was lost.
        if not base.get('pdf_path') and not papers.get(paper,{}).get('pdf_path') and paper and rows[0].get('year'):
            base['pdf_path']=str(Path('data')/'pdfs'/str(rows[0]['year'])/(str(paper)+'.pdf'))
        recovered=with_pdf_context(base,papers,root)
        text=source_text(recovered)
        if text['context']:
            ctx=text['context'];ctx_source=text['context_source']
    return cap,ctx,cap_source,ctx_source

def enrich(obj, root=sm.ROOT, activate=False):
    """Returns detailed audit. A new manifest is created only after every image and text passes.
    The original archive remains immutable; metadata/path changes necessarily produce a new ID.
    """
    root=Path(root).resolve()
    old_id=obj['sample_set_id']
    if 'set_'+sm.digest({k:v for k,v in obj.items() if k!='sample_set_id'})!=old_id:
        raise ValueError('原清单 SHA256 校验失败')
    sm.index_rows(obj['samples'])
    if obj['source']!='A':
        raise ValueError('此功能只按 Dataset A 原论文补齐文本；Dataset B 不自动继承。')
    data=root/'data'
    candidates={r['candidate_id']:r for r in read_rows(data/'candidates.jsonl') if r.get('candidate_id')}
    papers={r['paper_id']:r for r in read_rows(data/'papers.jsonl') if r.get('paper_id')}
    generations=defaultdict(list)
    for g in read_rows(data/'generations.jsonl'):
        if g.get('status')=='ok': generations[g.get('candidate_id')].append(g)
    groups=defaultdict(list)
    for row in obj['samples']:
        groups[row['candidate_id']].append(row)
    texts={}
    for cid,rows in groups.items():
        texts[cid]=candidate_group(rows,candidates,papers,generations,root)
    updated=[]; missing=[]; image_errors=[]; changes=[]
    for row in obj['samples']:
        r=dict(row)
        try:
            r['image_path']=local_image(row,root)
        except (ValueError,OSError) as exc:
            image_errors.append({'image_id':row['image_id'],'error':str(exc)})
        cap,ctx,cap_source,ctx_source=texts[row['candidate_id']]
        if not present(r.get('caption')) and cap: r['caption']=cap
        if not present(r.get('context')) and ctx: r['context']=ctx
        if not present(r.get('caption')) or not present(r.get('context')):
            missing.append({'image_id':r['image_id'],'candidate_id':r['candidate_id'],'paper_id':r['paper_id'],
                            'caption_missing':not present(r.get('caption')),'context_missing':not present(r.get('context'))})
        if r!=row:
            changes.append({'image_id':r['image_id'],'candidate_id':r['candidate_id'],
                'caption_added':not present(row.get('caption')) and present(r.get('caption')),
                'context_added':not present(row.get('context')) and present(r.get('context')),
                'caption_source':cap_source,'context_source':ctx_source,'path_relocated':r['image_path']!=row['image_path']})
        updated.append(r)
    audit={'original_sample_set_id':old_id,'new_sample_set_id':None,'total':len(updated),
           'human':sum(r['label']==0 for r in updated),'ai':sum(r['label']==1 for r in updated),
           'caption_complete':sum(present(r.get('caption')) for r in updated),
           'context_complete':sum(present(r.get('context')) for r in updated),
           'verified_images':len(updated)-len(image_errors),'missing_text':missing,'image_errors':image_errors,'changes':changes}
    if missing or image_errors:
        return audit
    # No other fields, selected rows or hashes may change.
    ignored={'caption','context','image_path'}
    for prev,new in zip(obj['samples'],updated):
        assert {k:v for k,v in prev.items() if k not in ignored}=={k:v for k,v in new.items() if k not in ignored}
    payload={**{k:v for k,v in obj.items() if k not in ('sample_set_id','samples')},'samples':updated}
    sid='set_'+sm.digest(payload)
    sm.SET_DIR.mkdir(parents=True,exist_ok=True)
    old_path=sm.SET_DIR/(old_id+'.json')
    new_path=sm.SET_DIR/(sid+'.json')
    for path,content in ((old_path,obj),(new_path,{**payload,'sample_set_id':sid})):
        if not path.exists():
            try:
                with path.open('x',encoding='utf-8') as f: json.dump(content,f,ensure_ascii=False,indent=2)
            except FileExistsError: pass
        sm.load(path.stem,verify=False)
    sm.load(sid,verify=True)
    audit['new_sample_set_id']=sid
    audit_dir=sm.SET_DIR/'text_migrations'
    audit_dir.mkdir(exist_ok=True)
    (audit_dir/(sid+'.json')).write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    if activate: sm.activate(sid)
    return audit

def main():
    import argparse
    p=argparse.ArgumentParser(description='Recover original 160 images and enrich original-paper text')
    p.add_argument('--manifest',type=Path,default=ARCHIVE)
    p.add_argument('--root',type=Path,default=sm.ROOT)
    p.add_argument('--activate',action='store_true')
    args=p.parse_args()
    audit=enrich(read_frozen(args.manifest),args.root,args.activate)
    print(json.dumps(audit,ensure_ascii=False,indent=2))
    if not audit['new_sample_set_id']: raise SystemExit(2)

if __name__=='__main__': main()
