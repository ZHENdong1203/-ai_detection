"""External empirical-focus development protocol; no B labels in plan or fitting.

A annotations may overlap A calibration images. This is training, not an
independent or OOF performance claim. The B target sources are precommitted.
"""
from pathlib import Path
from . import v7, sample_manager as sm, human_evidence_knowledge as knowledge

VERSION='v82_external_empirical_fit_v1'
PREFIX='empfit_'


def source_rows(rows):
    sources=[]
    for row in rows:
        source={k:row.get(k) for k in knowledge.KEYS}
        if not all(source.values()) or not v7.HASH.fullmatch(str(source['image_sha256'])) or str(source['paper_id']).startswith('b_unknown_'):
            raise ValueError('来源身份不完整，不能建立实证 Profile')
        sources.append(source)
    if not sources or len({r['image_id'] for r in sources})!=len(sources):
        raise ValueError('来源集合为空或 Image ID 重复')
    return sorted(sources,key=lambda r:r['image_id'])


def check_isolation(train,profile,target):
    target=source_rows(target); train=source_rows(train)
    knowledge.validate(profile,target)
    if profile['mode']!='isolated_annotation_profile' or not profile['focused_dimensions']:
        raise ValueError('没有独立来源且达到共同异常阈值的优先维度；不创建与 Rubric-only 等价的新实验')
    # Group across both calibration and annotation sources, including aliases.
    sources=train+profile['sources']
    if any(knowledge._overlap(sources,target).values()):
        raise ValueError('A 开发资料与 B 目标来源重合')
    groups=v7.group_ids(target+sources)
    if set(groups[:len(target)])&set(groups[len(target):]):
        raise ValueError('A/B 间接来源组重合')


def validate_plan(plan,train,profile):
    if plan.get('version')!=VERSION or plan.get('profile_sha256')!=profile.get('profile_sha256'):
        raise ValueError('实证开发协议/分离 Profile 不匹配')
    if plan.get('training_source_sha256')!=v7.digest(source_rows(train)):
        raise ValueError('实证开发集来源发生变化')
    target=source_rows(plan['target_sources'])
    if plan.get('target_source_sha256')!=v7.digest(target):
        raise ValueError('预先固定的外部测试来源发生变化')
    check_isolation(train,profile,target)


def validate_test(model,samples):
    if 'external_empirical' not in model:return
    plan=model['external_empirical']
    if v7.digest(source_rows(samples))!=plan.get('target_source_sha256'):
        raise ValueError('该实证模型仅适用于预先固定的 Dataset B 来源与图片字节')
    validate_plan(plan,model['core_model']['training_sources'],model['human_evidence_profile'])


def prepare_model(parent_option,target_samples,progress=None,notify=None):
    """Calibrate on the parent's exact frozen A set; never predict or score B here."""
    from . import v82_agent_experiment as runner, v8_agent_experiment as old
    _,target=sm.require_frozen(target_samples)
    if any(r['dataset']!='B' for r in target):raise ValueError('必须先冻结独立的 B 图片')
    parent=v7.load_json(parent_option['path'])
    if parent_option.get('version')!='V8.2' or parent.get('external_empirical') or parent['model_sha256']!=parent_option['sha']:
        raise ValueError('请选择原有的 V8.2 冻结模型作为开发配置来源')
    core=parent['core_model']; base=core['baseline']
    runner.fusion.validate_target(target,parent,core['schema'],base,('v7','full'))
    train=sm.samples_for(parent['training_sample_set_id'],verify=True)
    if any(r['dataset']!='A' for r in train):raise ValueError('只允许在 A 上拟合')
    if source_rows(train)!=source_rows(core['training_sources']):raise ValueError('父模型与 A 来源不一致')
    conf=old.base_config(train,base['provider'],base['input_mode'])
    if any(conf[k]!=base[k] for k in v7.BASE_KEYS):raise ValueError('当前 .env 模型/Prompt 与父模型不同')
    sources=source_rows(target)
    name=PREFIX+v7.digest([VERSION,parent['model_sha256'],v7.digest(sources)])[:20]
    stage=runner.OUT/runner.STAGE_DIR/name
    plan_path=stage/'external_plan.json'
    if plan_path.is_file():
        record=v7.load_json(plan_path)
        if record.get('sha256')!=v7.digest({k:v for k,v in record.items() if k!='sha256'}):raise ValueError('外部开发计划已变更')
        plan=record['plan'];profile=record['profile'];baseline_path=record['baseline_path']
    else:
        profile=knowledge.build(sources)
        plan={'version':VERSION,'parent_model_sha256':parent['model_sha256'],
              'training_source_sha256':v7.digest(source_rows(train)),'target_sources':sources,
              'target_source_sha256':v7.digest(sources),'profile_sha256':profile['profile_sha256'],
              'scope':'A development only; B reference labels excluded; no A OOF performance publication',
              'interpretation':'Exploratory if B outcomes have already informed the protocol.'}
        validate_plan(plan,train,profile)
        baseline_path=None
        parent_baseline=runner.OUT/'runs'/(Path(parent_option['path']).parent.name+'_baseline')
        if parent_baseline.is_dir():
            # A mismatching existing parent baseline is a hard error, not silent substitution.
            old.load_history(parent_baseline,conf,train)
            baseline_path=str(parent_baseline.resolve())
        record={'plan':plan,'profile':profile,'baseline_path':baseline_path}
        v7.write_json(plan_path,{**record,'sha256':v7.digest(record)},immutable=True)
    if plan.get('parent_model_sha256')!=parent['model_sha256'] or plan.get('target_source_sha256')!=v7.digest(sources):
        raise ValueError('父模型/目标来源不匹配')
    validate_plan(plan,train,profile)
    runner.run_many(train,base['provider'],('full',),name,progress,notify,schema=core['schema'],
                    baseline_path=baseline_path,input_mode=base['input_mode'],external_fit={'plan':plan,'profile':profile})
    path=stage/'frozen_model.json'
    if not path.is_file():return name,None
    model=v7.load_json(path)
    runner.fusion.validate_target(target,model,core['schema'],base,('full','v7'))
    return name,path
