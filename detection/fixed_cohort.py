"""One immutable historical image cohort; metadata repairs never change pictures."""
from . import sample_manager as sm, frozen_text as ft
from sample_text import present

def archive():
    obj = ft.read_frozen(ft.ARCHIVE)
    rows = obj['samples']
    if len(rows) != 160 or sum(r['label'] == 0 for r in rows) != 80 or sum(r['label'] == 1 for r in rows) != 80:
        raise ValueError('冻结清单必须恰好包含 Human 80 / AI 80')
    return obj

def identity(rows):
    return {r['image_id']: {k:v for k,v in r.items() if k not in ('image_path','caption','context','sample_set_id')} for r in rows}

def equivalent(rows, original=None):
    original = archive()['samples'] if original is None else original
    return len(rows)==len(original) and identity(rows)==identity(original)

def save_manifest(obj):
    sm.SET_DIR.mkdir(parents=True, exist_ok=True)
    path = sm.SET_DIR / (obj['sample_set_id'] + '.json')
    try:
        with path.open('x', encoding='utf-8') as f:
            import json
            json.dump(obj, f, ensure_ascii=False, indent=2)
    except FileExistsError:
        pass
    return sm.load(obj['sample_set_id'])

def resolve(verify=False):
    original = archive()
    save_manifest(original)  # enables historical image-only result reads after migration
    options = []
    for sid in sm.list_sets():
        try:
            obj=sm.load(sid)
            if not equivalent(obj['samples'], original['samples']): continue
            if verify: sm.load(sid, verify=True)
            score=sum(present(r.get(k)) for r in obj['samples'] for k in ('caption','context'))
            options.append((score, sid == sm.active_id(), sid, obj))
        except (OSError, ValueError, KeyError, TypeError): continue
    if options:
        obj=max(options, key=lambda x:x[:3])[3]
        return [{**r,'sample_set_id':obj['sample_set_id']} for r in obj['samples']]
    # Restore moved paths only when the archived bytes match. Do not sample.
    rows=[{**r,'image_path':ft.local_image(r,sm.ROOT)} for r in original['samples']]
    payload={**{k:v for k,v in original.items() if k not in ('sample_set_id','samples')},'samples':rows}
    obj=save_manifest({**payload,'sample_set_id':'set_'+sm.digest(payload)})
    return sm.samples_for(obj['sample_set_id'],verify=True)

def input_ready(samples, mode):
    if mode == 'context_aware' and any(not present(r.get(k)) for r in samples for k in ('caption','context')):
        raise ValueError('固定样本尚未补齐原论文 Caption / Context；请先补齐文本，不允许以空文本运行该模式。')

def repair_text():
    obj=archive()
    return ft.enrich(obj, activate=True)
