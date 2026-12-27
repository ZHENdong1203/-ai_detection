"""Read-only model discovery and independent Dataset B runner/results."""
from pathlib import Path
from .benchmark import OUT, read_jsonl
from . import v7, sample_manager as sm

def _runners():
    from . import v81_agent_experiment as v81, v82_agent_experiment as v82
    return {'V8.1':v81,'V8.2':v82}

def model_options():
    options={}
    for version,runner in _runners().items():
        for path in sorted((OUT/runner.STAGE_DIR).glob('*/frozen_model.json')):
            try:
                model=v7.load_json(path)
                if model.get('version')!=runner.fusion.VERSION or model.get('protocol')!=runner.fusion.PROTOCOL:
                    continue
                if model.get('model_sha256')!=v7.digest({k:v for k,v in model.items() if k!='model_sha256'}):
                    continue
                core=model['core_model']
                if core.get('hash_verification')!='actual_frozen_image_bytes':
                    continue
                variants=[k for k in ('full','no_human_evidence') if k in model['residual_models']]
                if not variants:
                    continue
                options[str(path)]={'path':path,'version':version,'baseline':core['baseline'],
                                     'schema':core['schema'],'variants':variants,'sha':model['model_sha256'],
                                     'profile':{k:(model.get('human_evidence_profile') or {}).get(k) for k in ('mode','source_count','focused_dimensions')},
                                     'external_empirical':model.get('external_empirical')}
            except (OSError,ValueError,TypeError,KeyError):
                continue
    return options

def run_id(samples, option, variant):
    prefix='b_v82emp_' if option.get('external_empirical') else 'b_'+option['version'].replace('.','').lower()+'_'
    return prefix+v7.digest(
        [samples[0]['sample_set_id'],option['sha'],variant])[:12]

def run_test(samples,option,variant,progress=None,notify=None):
    """No refit: the backend enforces A/B source isolation and frozen params."""
    if variant not in option['variants'] or any(s['dataset']!='B' for s in samples):
        raise ValueError('必须选择已冻结的 Agent 配置及 Dataset B')
    runner=_runners()[option['version']]
    from .baseline import model_settings
    from .v8_agent_experiment import base_config
    base=option['baseline'];provider=base['provider']; mode=base['input_mode']
    if model_settings(provider)[2]!=base['model']:
        raise ValueError(f'.env 中的检测模型必须与冻结模型一致：{provider} / {base["model"]}')
    model=v7.load_json(option['path'])
    if model.get('model_sha256')!=option['sha']:
        raise ValueError('所选冻结模型已改变，请刷新页面。')
    config=base_config(samples,provider,mode)
    runner.fusion.validate_target(samples,model,option['schema'],{k:config[k] for k in v7.BASE_KEYS},(variant,'v7'))
    name=run_id(samples,option,variant)
    extra={}
    if model.get('external_empirical'):
        if not option.get('external_empirical'):raise ValueError('实证模型元数据不一致，请刷新页面')
        # Prefer the exact parent B Direct VLM (not the parent's Agent outputs).
        # The baseline choice is locked on first run; do not switch on resume.
        from . import v8_agent_experiment as old
        stage=OUT/runner.STAGE_DIR/name/'run_config.json'
        if stage.is_file():
            source=v7.load_json(stage)['baseline_source']
            if source!='fresh_vlm':extra['baseline_path']=source
        else:
            parent_name=run_id(samples,{'version':'V8.2','sha':model['external_empirical']['parent_model_sha256']},'full')
            parent_baseline=OUT/'runs'/(parent_name+'_baseline')
            if (parent_baseline/'predictions.jsonl').is_file():
                old.load_history(parent_baseline,config,samples)
                extra['baseline_path']=parent_baseline
    result=runner.run_many(samples,provider,(variant,),name,progress,notify,
                           schema=option['schema'],frozen_model_path=option['path'],input_mode=mode,**extra)
    return name,result

def result_groups():
    """Dataset B only; leave fixed-160 catalog and all experiment files untouched."""
    groups={}
    for version,runner in _runners().items():
        for config_path in (OUT/runner.STAGE_DIR).glob('*/run_config.json'):
            try:
                cfg=v7.load_json(config_path)
                if cfg.get('evaluation_mode')!='dataset_b_frozen_test':continue
                name=config_path.parent.name
                sid=cfg['baseline']['sample_set_id']
                samples=sm.samples_for(sid)
                if any(r['dataset']!='B' for r in samples):continue
                results={}
                for variant in ('baseline',*cfg['variants']):
                    folder=OUT/'runs'/(name if variant=='full' else name+'_'+variant)
                    if not (folder/'predictions.jsonl').is_file():continue
                    conf=v7.load_json(folder/'config.json')
                    if conf.get('sample_set_id')!=sid or conf.get('v8_stage_run_id')!=name:continue
                    if any(conf.get(k)!=cfg['baseline'].get(k) for k in ('provider','model','input_mode')):continue
                    if variant=='baseline' and conf.get('method')!='baseline':continue
                    if variant!='baseline' and (conf.get('method')!='multi_agent' or conf.get('ablation')!=variant or conf.get('v8_frozen_model_sha256')!=cfg.get('frozen_model_sha256')):continue
                    records=read_jsonl(folder/'predictions.jsonl')
                    expected={s['image_id']:s for s in samples}
                    if any(r.get('image_id') not in expected or v7.identity(r)!=v7.identity(expected[r['image_id']]) or
                           not v7.same_input_text(r,expected[r['image_id']],cfg['baseline']['input_mode']) for r in records):continue
                    idx,_=v7.index_records(records)
                    results[variant]={'rows':list(idx.values()),'folder':folder}
                if results:
                    groups[(version,name)]={'samples':samples,'config':cfg,'results':results}
            except (OSError,KeyError,ValueError,TypeError):
                continue
    return groups

def summarize(group):
    from .experiment import evaluate
    from .paired_evaluation import full_metrics, state, mcnemar
    expected={s['image_id']:s for s in group['samples']}
    rows=[];by_variant={}
    labels={'baseline':'Direct VLM','v7':'V7 Anchor','full':'Agent Full','no_human_evidence':'Agent（关闭人工证据）'}
    profile=group['config'].get('human_evidence_profile') or {}
    if group['config'].get('external_empirical'):labels['full']='Agent Empirical Profile'
    elif profile.get('mode')=='rubric_only':labels['full']='Agent Full (Rubric-only)'
    for variant, item in group['results'].items():
        records=item['rows']
        valid=[r for r in records if state(r,expected[r['image_id']]) in ('wrong','correct')]
        overall=evaluate(valid)['overall']; full=full_metrics(records,group['samples'])
        rows.append({'方法':labels.get(variant,variant),'配置':variant,'N':full['n'],'有效预测':full['valid'],
                     'Coverage':full['coverage'],'Accuracy':full['accuracy'],'Macro F1':full['macro_f1'],
                     'Balanced Accuracy':full['balanced_accuracy'],'AI Recall':full['ai_recall'],
                     'AI Precision（有效）':overall['precision_ai'],'Human FPR':full['human_fpr'],
                     'AUROC（有效）':overall['auroc']})
        by_variant[variant]={'overall':overall,'full':full,'valid':{r['image_id']:r for r in valid}}
    comparisons=[]
    direct=by_variant.get('baseline')
    if direct:
        for key,value in by_variant.items():
            if key=='baseline':continue
            common=set(direct['valid'])&set(value['valid'])
            corrected=sum(direct['valid'][i]['prediction']!=expected[i]['label'] and value['valid'][i]['prediction']==expected[i]['label'] for i in common)
            regressed=sum(direct['valid'][i]['prediction']==expected[i]['label'] and value['valid'][i]['prediction']!=expected[i]['label'] for i in common)
            comparisons.append({'方法':labels.get(key,key),'共同有效':len(common),'纠正':corrected,'新增误判':regressed,
                                'McNemar p（探索性）':mcnemar(corrected,regressed) if common else None})
    return rows,by_variant,comparisons


def empirical_parent_comparison(group,groups):
    """Read-only paired comparison against the *precommitted* parent, never rank/select models."""
    plan=group['config'].get('external_empirical')
    if not plan or 'full' not in group['results']:return None
    name=run_id(group['samples'],{'version':'V8.2','sha':plan['parent_model_sha256']},'full')
    parent=groups.get(('V8.2',name))
    if not parent or 'full' not in parent['results']:return None
    if parent['config'].get('frozen_model_sha256')!=plan['parent_model_sha256'] or parent['config']['baseline']!=group['config']['baseline']:
        return None
    if {r['image_id']:v7.identity(r) for r in parent['samples']}!={r['image_id']:v7.identity(r) for r in group['samples']}:return None
    from .paired_evaluation import mcnemar,state
    a,ad,_=summarize(parent);b,bd,_=summarize(group)
    expected={r['image_id']:r for r in group['samples']}
    ar=ad['full']['valid'];br=bd['full']['valid'];common=set(ar)&set(br)
    fixed=sum(state(ar[i],expected[i])=='wrong' and state(br[i],expected[i])=='correct' for i in common)
    regressed=sum(state(ar[i],expected[i])=='correct' and state(br[i],expected[i])=='wrong' for i in common)
    left=next(r for r in a if r['配置']=='full');right=next(r for r in b if r['配置']=='full')
    return {'parent_run':name,'rows':[left,right],'common':len(common),'fixed':fixed,'regressed':regressed,
            'mcnemar_p':mcnemar(fixed,regressed) if common else None,
            'same_direct_predictions':group['config'].get('baseline_source')==str((parent['results']['baseline']['folder']).resolve()) if 'baseline' in parent['results'] else False}
