"""Read-only experiment discovery; result identity is decided by metadata.

Run names are user-editable, and shorter V7/V8 names do not share the old
agent_ prefix. Never classify a Direct control as Agent just because it
belongs to a V8 batch.
"""
from pathlib import Path
import json
import re
from .benchmark import read_jsonl

V8='v8_adaptive_visual_agent'
V81='v81_conflict_visual_agent'
V82='v82_human_evidence_visual_agent'
V7='v7_quantitative_agent'

def read_config(folder):
    try:
        value=json.loads((Path(folder)/'config.json').read_text(encoding='utf-8-sig'))
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError,TypeError):
        return {}

def _version(obj):
    version=obj.get('prompt_version')
    if version==V82 or obj.get('v82_stage_run_id'):return 'V8.2'
    if version==V81 or obj.get('v81_stage_run_id'):return 'V8.1'
    if version==V8 or obj.get('v8_stage_run_id'):
        return 'V8'
    if version==V7 or obj.get('v7_stage_run_id'):
        return 'V7'
    return '历史架构'

def agent_version(conf, rows=()):
    """Return a display version, or None for non-Agent results."""
    if conf.get('method') in ('baseline','enhanced_baseline'):
        return None
    if conf.get('method')=='multi_agent' or conf.get('prompt_version') in (V7,V8,V81,V82):
        return _version(conf)
    # Unconfigured legacy files only: inspect all records, not an arbitrary
    # prefix or just the first three successes.
    for r in rows:
        if not isinstance(r,dict):continue
        if r.get('prompt_version') in (V7,V8,V81,V82) or isinstance(r.get('agent_trace'),dict):
            return _version(r)
    return None

def discover_runs(root):
    """Newest persisted predictions first; config is authoritative.

    This deliberately does not consider checkpoint directories finalized runs.
    Incomplete files with an Agent config remain discoverable for diagnostics.
    """
    root=Path(root)
    if not root.is_dir():
        return {}
    candidates=[]
    for folder in root.iterdir():
        path=folder/'predictions.jsonl'
        if not folder.is_dir() or not path.is_file():
            continue
        try:
            modified=path.stat().st_mtime_ns
        except OSError:
            continue
        conf=read_config(folder)
        version=agent_version(conf)
        if version is None and conf.get('method') not in ('baseline','enhanced_baseline'):
            try:version=agent_version(conf,read_jsonl(path))
            except (OSError,ValueError,TypeError):pass
        candidates.append((modified,folder.name,folder,conf,version))
    return {name:{'folder':folder,'config':conf,'version':version,'modified':modified}
            for modified,name,folder,conf,version in sorted(candidates,key=lambda x:(-x[0],x[1]))}

def run_title(name,entry):
    conf=entry['config']
    version=entry['version'] or 'Baseline'
    ablation=conf.get('ablation')
    if version in ('V8','V8.1','V8.2'):
        variant={'full':'Full Agent','v7':'V7 对照','no_planning':'No Planning',
                 'no_reflection':'No Reflection','no_conflict_gate':'No Conflict Gate','fixed_tools':'Fixed Tools','no_human_evidence':'No Human Evidence','no_annotation_focus':'Rubric Only'}.get(ablation,ablation or 'Agent')
    else:
        variant=ablation or 'Agent'
    mode={'image_only':'Image-only','context_aware':'Caption-Context'}.get(conf.get('input_mode'),'未知输入')
    return f'{version} · {variant} · {conf.get("provider") or "未知模型"} · {mode} · {name}'

def v8_saved_status(out,run_id):
    """Inspect saved V8 artifacts, never launch or resume inference."""
    if not isinstance(run_id,str) or run_id in ('.','..') or not re.fullmatch(r'[A-Za-z0-9_.-]+',run_id):
        return None
    out=Path(out);stage=out/'v8_agent_runs'/run_id
    if not stage.is_dir():
        return None
    def obj(filename):
        try:
            value=json.loads((stage/filename).read_text(encoding='utf-8-sig'))
            return value if isinstance(value,dict) else {}
        except (OSError,ValueError,TypeError):
            return {}
    signature=obj('run_config.json')
    status=obj('status.json')
    variants=signature.get('variants') or ['full']
    variants=tuple(v for v in variants if v in ('full','v7','no_planning','no_reflection','fixed_tools'))
    expected=len((signature.get('baseline') or {}).get('image_ids') or [])
    if not expected and status.get('evidence_complete') is not None:
        expected=status.get('evidence_complete',0)+status.get('pending',0)
    saved=[];missing=[]
    for variant in variants:
        result_id=run_id if variant=='full' else run_id+'_'+variant
        folder=out/'runs'/result_id
        conf=read_config(folder)
        path=folder/'predictions.jsonl'
        if conf.get('method')=='multi_agent' and conf.get('v8_stage_run_id')==run_id and path.is_file():
            try: published=path.stat().st_size>0
            except OSError:published=False
        else:published=False
        (saved if published else missing).append(result_id)
    return {'run_id':run_id,'expected':expected,'evidence_complete':status.get('evidence_complete'),
            'saved':saved,'missing':missing,'report_exists':(stage/'report.json').is_file(),
            'failures':status.get('failures') or [],'status_exists':(stage/'status.json').is_file(),
            'resume_config':{'provider':(signature.get('baseline') or {}).get('provider'),
                             'model':(signature.get('baseline') or {}).get('model'),
                             'input_mode':(signature.get('baseline') or {}).get('input_mode'),
                             'sample_set_id':(signature.get('baseline') or {}).get('sample_set_id'),
                             'schema':signature.get('schema'),'variants':list(variants),
                             'baseline_source':signature.get('baseline_source'),
                             'evaluation_mode':signature.get('evaluation_mode')}}
