"""Original-paper text shared by Human and AI images. Never infer it from the generated image/prompt."""
from pathlib import Path
import json
import os
import tempfile
from datetime import datetime, timezone
import re

ROOT = Path(__file__).resolve().parent

def present(value):
    return isinstance(value, str) and bool(value.strip())

def first(*values):
    return next((v for v in values if present(v)), '')

def read_rows(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()] if path.exists() else []

def source_text(candidate):
    """Use the same priority for all providers, modes and benchmark classes."""
    caption = first(candidate.get('caption'))
    for k in ('figure_context', 'method_context', 'context', 'nearby_context'):
        if present(candidate.get(k)):
            return dict(caption=caption, context=candidate[k], context_source=candidate.get('context_source') or k)
    return dict(caption=caption, context='', context_source='missing')

def with_pdf_context(candidate, papers=None, root=ROOT):
    """Only read the original, locally available PDF; no model/network calls."""
    row = dict(candidate)
    if present(source_text(row)['context']):
        return row
    paper = (papers or {}).get(row.get('paper_id'), {})
    path = row.get('pdf_path') or paper.get('pdf_path')
    path = Path(root) / path if path else None
    if path is None or not path.is_file():
        if row.get('paper_id') and row.get('year'):
            path=Path(root)/'data'/'pdfs'/str(row['year'])/(str(row['paper_id'])+'.pdf')
        if path is None or not path.is_file():
            return row
    try:
        import pymupdf as fitz
        from figure_context import extract_context, figure_page_context
        number = int(row['figure_no'])
        page = row.get('page')
        if not page:
            match = re.search(r'_p(\d+)$', str(row.get('candidate_id','')))
            page = int(match.group(1)) if match else None
        with fitz.open(path) as doc:
            result = extract_context(doc, number, row.get('caption',''))
            row.update(result)
            if present(source_text(row)['context']):
                row['context_source'] = 'pdf_figure_reference' if result.get('figure_context') else 'pdf_method_section'
                return row
            nearby = figure_page_context(doc, page)
            if nearby:
                row.update(context=nearby, context_source='pdf_figure_page_body')
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        # An absent/unreadable PDF or unknown figure page is a real missing context.
        pass
    return row

def inherited_generation(candidate, generation=None):
    """Flatten source caption/context into each generation record, without touching image bytes."""
    row = dict(generation or {})
    fields = source_text(candidate)
    for k in ('paper_id','figure_no','figure_context','nearby_context','method_context','method_section_context'):
        if k in candidate:
            row[k] = candidate[k]
    row.update(fields)
    row['text_status'] = 'complete' if present(fields['caption']) and present(fields['context']) else 'missing_source_text'
    return row


def write_image_metadata(generation, root=ROOT):
    """Store an individual, non-image sidecar next to an actual generated image.
    Do not write outside data/generated or change image content.
    """
    path=generation.get('generated_path')
    if not path: return False
    root=Path(root).resolve()
    image=(root/path).resolve()
    if not image.is_file() or not image.is_relative_to((root/'data'/'generated').resolve()):
        return False
    target=image.with_suffix('.metadata.json')
    content=json.dumps(generation,ensure_ascii=False,indent=2)
    if target.exists() and target.read_text(encoding='utf-8')==content:
        return False
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=target.parent,delete=False) as f:
            tmp=Path(f.name); f.write(content); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,target)
    finally:
        if tmp:tmp.unlink(missing_ok=True)
    return True

def backfill_generations(root=ROOT):
    """Explicit maintenance operation: preserve all rows and back up the old JSONL.
    Run while generation/other writers are stopped. No images are generated or changed.
    """
    data=Path(root)/'data'
    path=data/'generations.jsonl'
    if not path.exists():
        return dict(total=0, updated=0, complete=0, missing=0, backup=None, sidecars_written=0, sidecar_errors=[])
    original=path.read_bytes()
    rows=[json.loads(line) for line in original.decode('utf-8-sig').splitlines() if line.strip()]
    candidates={r['candidate_id']:r for r in read_rows(data/'candidates.jsonl') if r.get('candidate_id')}
    papers={r['paper_id']:r for r in read_rows(data/'papers.jsonl') if r.get('paper_id')}
    cache={}
    new=[]; total=updated=complete=0
    for g in rows:
        result=g
        if g.get('status')=='ok':
            total+=1
            cid=g.get('candidate_id')
            candidate=candidates.get(cid)
            if candidate:
                if cid not in cache:
                    cache[cid]=with_pdf_context(candidate,papers,root)
                source=cache[cid]
                # Historical source fields already recorded are not lost when a local PDF is absent.
                source=dict(source)
                if not present(source_text(source)['context']) and present(g.get('context')) and g.get('paper_id')==source.get('paper_id'):
                    source.update(context=g['context'],context_source=g.get('context_source') or 'original_paper_snapshot')
                result=inherited_generation(source,g)
            complete+=int(present(result.get('caption')) and present(result.get('context')))
            updated+=int(result!=g)
        new.append(result)
    backup=None
    if updated:
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        backup=path.with_name(f'generations.before_text_{stamp}.jsonl')
        # Preserve original bytes, including failures/duplicate historical attempts.
        backup.write_bytes(original)
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
                tmp=Path(f.name)
                for row in new: f.write(json.dumps(row,ensure_ascii=False)+'\n')
                f.flush(); os.fsync(f.fileno())
            if path.read_bytes()!=original:
                raise RuntimeError('生成记录已被其他任务修改，请停止生成任务后重试。')
            os.replace(tmp,path)
        finally:
            if tmp: tmp.unlink(missing_ok=True)
    sidecars=0;errors=[]
    latest={r.get('generated_path'):r for r in new if r.get('status')=='ok' and r.get('generated_path')}
    for row in latest.values():
        try:sidecars+=int(write_image_metadata(row,root))
        except (OSError,ValueError) as exc:errors.append({'generated_path':row.get('generated_path'),'error':str(exc)})
    return dict(total=total,updated=updated,complete=complete,missing=total-complete,
                backup=str(backup) if backup else None,sidecars_written=sidecars,sidecar_errors=errors)
