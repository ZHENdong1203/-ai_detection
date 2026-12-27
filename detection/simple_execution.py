"""Backend defaults and resume logic; the UI does not expose internal stages."""
from pathlib import Path
from dataclasses import dataclass
from . import v7, v8_agent_experiment as v8, enhanced_baseline as eb, experiment, fixed_cohort as cohort
from . import v81_agent_experiment as v81, v82_agent_experiment as v82
from .baseline import model_settings
from .benchmark import OUT, read_jsonl
from .v7_agent_experiment import _safe_name

def default_id(kind,samples,provider,mode,methods=()):
    cfg=[kind,samples[0]['sample_set_id'],provider,mode,list(methods),model_settings(provider)[2]]
    if set(methods)&set(eb.ENSEMBLE): cfg.extend([model_settings('gpt')[2],model_settings('qwen')[2]])
    return f'{kind}_{provider}_{mode[:1]}_{v7.digest(cfg)[:12]}'

@dataclass(frozen=True)
class AgentRunSpec:
    """The run choice is explicit; toggling does not change existing protocols."""
    version: str
    variants: tuple
    id_kind: str
    preferred_variant: str

def agent_run_spec(version, experiment_kind='single', human_enabled=True):
    if version=='v81':
        if experiment_kind not in ('single','all'):raise ValueError('V8.1 不含人工证据模块')
        return AgentRunSpec(version,tuple(v81.ABLATIONS) if experiment_kind=='all' else ('full',),
                            'v81abl' if experiment_kind=='all' else 'v81','full')
    if version!='v82':raise ValueError('未知 Agent 版本')
    options={
        'all':AgentRunSpec(version,tuple(v82.ABLATIONS),'v82abl','full'),
        'evidence_pair':AgentRunSpec(version,('no_human_evidence','full'),'v82ev','full'),
        'focus':AgentRunSpec(version,('no_human_evidence','no_annotation_focus','full'),'v82evf','full'),
    }
    if experiment_kind=='single':
        return AgentRunSpec(version,('full',) if human_enabled else ('no_human_evidence',),
                            'v82' if human_enabled else 'v82off','full' if human_enabled else 'no_human_evidence')
    if experiment_kind not in options:raise ValueError('未知 Agent 实验配置')
    return options[experiment_kind]

def _guard_agent_id(name,version):
    _safe_name(name)
    stages={'v8':'v8_agent_runs','v81':v81.STAGE_DIR,'v82':v82.STAGE_DIR}
    for k,d in stages.items():
        if k!=version and (OUT/d/name/'run_config.json').is_file():
            raise ValueError(f'实验 ID 已属于 {k}；请为当前版本使用新 ID，历史结果保留。')

def run_configured_agent(samples,provider,mode,spec,name,reuse,progress=None,notify=None):
    _guard_agent_id(name,spec.version)
    runner={'v81':run_agent_v81,'v82':run_agent_v82}.get(spec.version)
    if runner is None:raise ValueError('未知 Agent 版本')
    return runner(samples,provider,mode,spec.variants,name,reuse,progress,notify)

def latest_source(samples,provider,mode,exclude=()):
    options=v8.matching_baselines(samples,provider,mode)
    paths=[p for name,p in options.items() if name not in exclude]
    return max(paths,key=lambda p:(p.joinpath('predictions.jsonl').stat().st_mtime_ns,p.name)) if paths else None

def locked_path(value):
    if value in (None,'fresh','fresh_vlm'): return None
    return Path(value)

def resume_samples(samples,sid,mode):
    if sid==samples[0]['sample_set_id']: return samples
    saved=cohort.sm.samples_for(sid,verify=True)
    if not cohort.equivalent(saved,samples): raise ValueError('历史实验不是原冻结的 160 张图片')
    current={s['image_id']:s for s in samples}
    if any(not v7.same_input_text(s,current[s['image_id']],mode) for s in saved):
        raise ValueError('历史实验输入文本版本不同，请使用新 ID')
    return saved

def run_baseline(samples,provider,mode,methods,name,reuse,progress=None,notify=None,ack_unknown=False):
    _safe_name(name);cohort.input_ready(samples,mode)
    if tuple(methods)==('direct',):
        cp=OUT/'runs'/name/'config.json'
        if cp.is_file(): samples=resume_samples(samples,v7.load_json(cp)['sample_set_id'],mode)
        return experiment.run(samples,provider,mode,name,progress,reuse_history=reuse)
    stage=OUT/'enhanced_baseline_runs'/name/'run_config.json'
    if stage.is_file():
        saved=v7.load_json(stage)
        samples=resume_samples(samples,saved['sample_set_id'],mode)
        history={p:Path(v['path']) for p,v in saved['sources'].items() if isinstance(v,dict)}
    else:
        members=('gpt','qwen') if set(methods)&set(eb.ENSEMBLE) else (provider,)
        history={p:source for p in members if reuse and (source:=latest_source(samples,p,mode))}
    return eb.run_many(samples,provider,mode,methods,name,history=history,progress=progress,notify=notify,ack_unknown=ack_unknown)

def run_agent(samples,provider,mode,variants,name,reuse,progress=None,notify=None):
    _guard_agent_id(name,'v8');cohort.input_ready(samples,mode)
    stage=OUT/'v8_agent_runs'/name
    cp=stage/'run_config.json'
    if cp.is_file():
        saved=v7.load_json(cp)
        samples=resume_samples(samples,saved['baseline']['sample_set_id'],mode)
        # Complete operations are recovered locally; never incur new model charges for publishing.
        want=[k for k in v8.ABLATIONS if k in set(variants)|{'v7'}]
        if (saved['baseline']['provider']!=provider or saved['baseline']['input_mode']!=mode
            or saved['baseline']['sample_set_id']!=samples[0]['sample_set_id'] or saved['variants']!=want):
            raise ValueError('实验 ID 已绑定不同配置，请使用原配置或新 ID。')
        status=stage/'status.json'
        if status.is_file() and v7.load_json(status).get('evidence_complete')==len(samples):
            return v8.publish_saved_run(name,progress=progress,notify=notify)
        path=locked_path(saved['baseline_source'])
        schema=saved['schema']
    else:
        path=latest_source(samples,provider,mode) if reuse else None
        schema=v7.NATIVE
    return v8.run_many(samples,provider,variants,name,progress=progress,notify=notify,schema=schema,baseline_path=path,input_mode=mode)

def run_agent_v81(samples,provider,mode,variants,name,reuse,progress=None,notify=None):
    _guard_agent_id(name,'v81');cohort.input_ready(samples,mode)
    stage=OUT/v81.STAGE_DIR/name;cp=stage/'run_config.json'
    if cp.is_file():
        saved=v7.load_json(cp)
        samples=resume_samples(samples,saved['baseline']['sample_set_id'],mode)
        want=[k for k in v81.ABLATIONS if k in set(variants)|{'v7'}]
        if (saved['baseline']['provider']!=provider or saved['baseline']['input_mode']!=mode
            or saved['baseline']['sample_set_id']!=samples[0]['sample_set_id'] or saved['variants']!=want):
            raise ValueError('实验 ID 已绑定不同配置，请使用原配置或新 ID。')
        status=stage/'status.json'
        if status.is_file() and v7.load_json(status).get('evidence_complete')==len(samples):
            return v81.publish_saved_run(name,progress=progress,notify=notify)
        path=locked_path(saved['baseline_source']);schema=saved['schema']
    else:
        path=latest_source(samples,provider,mode) if reuse else None;schema=v7.NATIVE
    return v81.run_many(samples,provider,variants,name,progress=progress,notify=notify,schema=schema,baseline_path=path,input_mode=mode)

def run_agent_v82(samples,provider,mode,variants,name,reuse,progress=None,notify=None):
    _guard_agent_id(name,'v82');cohort.input_ready(samples,mode)
    stage=OUT/v82.STAGE_DIR/name;cp=stage/'run_config.json'
    if cp.is_file():
        saved=v7.load_json(cp)
        samples=resume_samples(samples,saved['baseline']['sample_set_id'],mode)
        want=[k for k in v82.ALL_ABLATIONS if k in set(variants)|{'v7'}]
        if (saved['baseline']['provider']!=provider or saved['baseline']['input_mode']!=mode
            or saved['baseline']['sample_set_id']!=samples[0]['sample_set_id'] or saved['variants']!=want):
            raise ValueError('实验 ID 已绑定不同配置，请使用原配置或新 ID。')
        status=stage/'status.json'
        if status.is_file() and v7.load_json(status).get('evidence_complete')==len(samples):
            return v82.publish_saved_run(name,progress=progress,notify=notify)
        path=locked_path(saved['baseline_source']);schema=saved['schema']
    else:
        path=latest_source(samples,provider,mode) if reuse else None;schema=v7.NATIVE
    return v82.run_many(samples,provider,variants,name,progress=progress,notify=notify,schema=schema,baseline_path=path,input_mode=mode)

def recover_completed():
    """Restore V8 stage-only outputs, offline and only for completed matching cohorts."""
    warnings=[]
    from . import sample_manager as sm
    original=cohort.archive()['samples']
    for runner,dirname in ((v8,'v8_agent_runs'),(v81,v81.STAGE_DIR),(v82,v82.STAGE_DIR)):
        for cp in (OUT/dirname).glob('*/run_config.json'):
            try:
                sig=v7.load_json(cp); stage=cp.parent; status=stage/'status.json'
                if sig.get('runner')!=runner.RUNNER_VERSION or not status.is_file(): continue
                if v7.load_json(status).get('evidence_complete')!=160: continue
                if not cohort.equivalent(sm.samples_for(sig['baseline']['sample_set_id']),original): continue
                targets=[runner._folder(stage.name,k) for k in ('baseline',*sig['variants'])]
                if all((p/'predictions.jsonl').is_file() and (p/'config.json').is_file() for p in targets): continue
                runner.publish_saved_run(stage.name)
            except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
                warnings.append(f'{cp.parent.name}: {exc}')
    return warnings
