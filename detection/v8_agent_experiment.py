"""Runnable V8 Agent and controlled factorial ablations in the existing workbench."""
from __future__ import annotations
import csv
import time
from collections import Counter
from pathlib import Path
from . import v7, v8_agent as controller, v8_fusion as fusion, v8_tools
from . import sample_manager as sm
from .baseline import detect,model_settings,PROMPT_VERSION as BASE_VERSION,PROMPT_HASH as BASE_HASH
from .benchmark import OUT, read_jsonl
from .experiment import evaluate
from .paired_evaluation import full_metrics
from .v7_agent_experiment import _safe_name,_check_base_row,_save_rows
from .portable_paths import flat_checkpoint,windows_extended,path_preflight

AGENT_VERSION='v8_adaptive_visual_agent'
RUNNER_VERSION='v8_agent_runner_v1'
ABLATIONS=controller.ABLATIONS
LABELS=controller.LABELS
PROMPT_HASH=v7.digest({'runner':RUNNER_VERSION,'controller':controller.PROTOCOL,'fusion':fusion.PROTOCOL,'base_prompt':BASE_HASH})

def base_config(samples,provider,input_mode,model_id=None):
    if input_mode not in v7.INPUT_MODES:raise ValueError('未知输入模式')
    if provider not in ('gpt','qwen'):raise ValueError('未知模型提供方')
    return {'method':'baseline','sample_set_id':samples[0]['sample_set_id'],'provider':provider,
            'model':model_id if model_id is not None else model_settings(provider)[2],'input_mode':input_mode,
            'prompt_version':BASE_VERSION,'prompt_hash':BASE_HASH,
            'image_ids':sorted(r['image_id'] for r in samples)}

def load_history(folder,conf,samples):
    old,idx,_=v7.open_run(folder,'baseline')
    if any(old.get(k)!=conf[k] for k in v7.BASE_KEYS) or set(idx)!=set(conf['image_ids']):
        raise ValueError('Baseline 模型、输入、Prompt 或完整 Image ID 集合不匹配')
    source_id=old['sample_set_id'];target_id=conf['sample_set_id']
    if source_id!=target_id:
        # A text/path-only migration never changes what Image Only saw. Both content-addressed
        # manifests and exact recorded identity must agree; target bytes are verified before use.
        if conf['input_mode']!='image_only':raise ValueError('Caption-Context 仅复用同一冻结清单')
        old_set=sm.load(source_id,verify=False)
        new_set=sm.load(target_id,verify=True)
        older={r['image_id']:r for r in old_set['samples']}
        newer={r['image_id']:r for r in new_set['samples']}
        strip=lambda r:{k:v for k,v in r.items() if k not in ('image_path','caption','context')}
        if set(older)!=set(newer) or any(strip(older[i])!=strip(newer[i]) for i in older):
            raise ValueError('跨清单 Image Only 复用仅允许原样本/哈希不变的文本或路径迁移')
        for s in samples:
            prev={**older[s['image_id']],'sample_set_id':source_id}
            _check_base_row(idx[s['image_id']],prev,old)
    result={}
    for s in samples:
        original=idx[s['image_id']]
        if source_id==target_id:_check_base_row(original,s,conf)
        row={**original,**s,'reused_from':Path(folder).name,'reused_from_sample_set_id':source_id}
        _check_base_row(row,s,conf)
        result[s['image_id']]=row
    return result

def matching_baselines(samples,provider,input_mode):
    if not samples:return {}
    conf=base_config(samples,provider,input_mode)
    result={}
    for p in sorted((OUT/'runs').glob('*/config.json')):
        try:
            if v7.load_json(p).get('method')!='baseline':continue
            load_history(p.parent,conf,samples)
            result[p.parent.name]=p.parent
        except (OSError,ValueError,KeyError,TypeError):continue
    return result

def compatible_models(samples,provider,schema,input_mode,variants):
    if not samples:return {}
    conf=base_config(samples,provider,input_mode);base={k:conf[k] for k in v7.BASE_KEYS}
    found={}
    for p in sorted((OUT/'v8_agent_runs').glob('*/frozen_model.json')):
        try:
            m=v7.load_json(p);fusion.validate_target(samples,m,schema,base,variants)
            found[p.parent.name]=p
        except (OSError,ValueError,KeyError,TypeError):continue
    return found

def _base_state(sample,provider,input_mode,conf,prior):
    if prior is not None:
        row=prior[sample['image_id']]
        return {'row':row,'historical':True,'latency_s':float(row.get('latency_s') or 0),'new_api_attempts':0}
    t=time.monotonic()
    data=detect(v7.vlm_input(sample,input_mode),provider,input_mode)
    elapsed=round(time.monotonic()-t,4)
    row={**sample,**data,'status':'ok','latency_s':elapsed}
    _check_base_row(row,sample,conf)
    return {'row':row,'historical':False,'latency_s':elapsed,'new_api_attempts':int(data.get('api_calls') or 1)}

def _core_state(sample,schema):
    from .v7_tools import extract
    t=time.monotonic();raw=extract(sample['image_path'],schema)
    v7.tool_features(raw,schema)
    return {'raw':raw,'latency_s':round(time.monotonic()-t,4)}

def _folder(run_name,variant):
    return OUT/'runs'/(run_name if variant=='full' else run_name+'_'+variant)

def _write_summary(stage,report,pred):
    v7.write_json(stage/'report.json',report)
    with (stage/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['variant','n','accuracy','macro_f1','balanced_accuracy','ai_recall','human_fpr','coverage','auroc','api_calls','optional_tool_calls','review_rate']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for k,m in report['metrics'].items():
            behavior=report['agent_behavior'].get(k,{})
            w.writerow({'variant':k,**m,'api_calls':behavior.get('api_calls'),'optional_tool_calls':behavior.get('optional_tool_calls'),'review_rate':behavior.get('review_rate')})
    with (stage/'paired_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        names=list(pred);fields=['image_id','paper_id','label','image_sha256']+[k+'_prediction' for k in names]+[k+'_score' for k in names]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,b in enumerate(pred['baseline']):
            w.writerow({**{k:b[k] for k in fields[:4]},**{k+'_prediction':pred[k][i]['prediction'] for k in names},
                        **{k+'_score':pred[k][i]['ai_score'] for k in names}})

def run_many(samples,provider,variants,run_name,progress=None,notify=None,
             schema=v7.NATIVE,frozen_model_path=None,baseline_path=None,input_mode='image_only',cached_only=False):
    _safe_name(run_name)
    stage=OUT/'v8_agent_runs'/run_name
    saved_signature=v7.load_json(stage/'run_config.json') if cached_only else None
    requested=set(variants)
    if not requested or not requested<=set(ABLATIONS):raise ValueError('未知或空的 V8 消融配置')
    # Always share and export V7 and original Baseline. Stable ordering for reproducibility.
    variants=tuple(k for k in ABLATIONS if k in requested|{'v7'})
    if schema not in v7.SCHEMAS:raise ValueError('未知 V7 核心特征版本')
    sid,samples=sm.require_frozen(samples);samples=sorted(samples,key=lambda r:r['image_id'])
    for s in samples:v7.validate_identity(s)
    if {s['label'] for s in samples}!={0,1} or len({s['dataset'] for s in samples})!=1:
        raise ValueError('固定样本需同一 Dataset 且有两类')
    # The offline path is locked to the saved model, not the current .env.
    locked_model=saved_signature['baseline']['model'] if cached_only else None
    if cached_only and (not isinstance(locked_model,str) or not locked_model):raise ValueError('历史模型 ID 无效')
    conf=base_config(samples,provider,input_mode,model_id=locked_model);base={k:conf[k] for k in v7.BASE_KEYS}
    dataset=samples[0]['dataset']
    if dataset=='A':
        if frozen_model_path:raise ValueError('Dataset A 使用固定分组 OOF，不加载其他融合模型')
        v7.development_splits(samples);model=None
    elif dataset=='B':
        if not frozen_model_path:raise ValueError('Dataset B 需选取已冻结的 Dataset A V8 模型')
        model=v7.load_json(frozen_model_path)
        fusion.validate_target(samples,model,schema,base,variants)
    else:raise ValueError('未知数据集')
    mode='development_oof' if model is None else 'dataset_b_frozen_test'
    targets=[_folder(run_name,k) for k in ('baseline',*variants)]
    path_preflight([flat_checkpoint(stage,'example','example'),stage/'frozen_model.json',*[t/'predictions.jsonl' for t in targets]])
    for target in targets:
        p=target/'config.json'
        if target.exists() and (not p.exists() or v7.load_json(p).get('v8_stage_run_id')!=run_name):
            # A failed earlier mkdir may leave an empty output directory.
            # It contains no user result to overwrite.
            if cached_only and target.is_dir() and not any(target.iterdir()):continue
            raise ValueError('实验目录与其他实验冲突，请使用新 ID：'+target.name)
    prior=load_history(baseline_path,conf,samples) if baseline_path and not cached_only else None
    signature={'runner':RUNNER_VERSION,'baseline':conf,'schema':schema,'variants':list(variants),
               'protocol':fusion.PROTOCOL,'agent_prompt_hash':PROMPT_HASH,'evaluation_mode':mode,
               'baseline_source':saved_signature['baseline_source'] if cached_only else str(Path(baseline_path).resolve()) if baseline_path else 'fresh_vlm',
               'history_digest':saved_signature['history_digest'] if cached_only else v7.digest([prior[k] for k in sorted(prior)]) if prior else None,
               'frozen_model_sha256':model['model_sha256'] if model else None,
               'context_input_digest':v7.digest([v7.context_input_sha256(s) for s in samples]) if input_mode=='context_aware' else None}
    if cached_only and signature!=saved_signature:
        raise ValueError('原始 V8 配置/协议、样本集或冻结模型不匹配，拒绝离线发布')
    v7.write_json(stage/'run_config.json',signature,immutable=True)
    outcomes={};failures=[];new_attempts=0;new_model_steps=0;new_tools=0;cache_hits=0;consecutive=0
    def log(msg):
        print('[V8 Agent] '+str(msg),flush=True)
        if notify:notify(str(msg))
    for i,s in enumerate(samples):
        iid=s['image_id']
        try:
            sm.validate_row_image(s)
            def step(name,request,producer):
                nonlocal new_attempts,new_model_steps,new_tools,cache_hits
                request_hash=v7.digest({'run':signature,'identity':v7.identity(s),'step':name,'request':request})
                loc=flat_checkpoint(stage,iid,name)
                legacy=windows_extended(stage/'checkpoints'/v7.digest(iid)/(v7.digest(name)+'.json'))
                cached=loc if loc.is_file() else legacy if legacy.is_file() else None
                if cached is not None:
                    record=v7.load_json(cached)
                    if (record.get('checksum')!=v7.digest({k:v for k,v in record.items() if k!='checksum'})
                        or record.get('request_sha256')!=request_hash):
                        raise ValueError('V8 步骤缓存校验失败：'+name)
                    data=record['payload']
                    if (name=='plan' or name.startswith('review_')) and (data.get('provider')!=provider or data.get('model')!=conf['model']):
                        raise ValueError('V8 步骤模型配置不匹配')
                    if cached!=loc and not cached_only:v7.write_json(loc,record,immutable=True)
                    cache_hits+=1
                    return data
                if cached_only:raise ValueError('离线发布缺少步骤缓存：'+name+'（未调用模型）')
                sm.validate_row_image(s)
                out=producer()
                if (name=='plan' or name.startswith('review_')) and (out.get('provider')!=provider or out.get('model')!=conf['model']):
                    raise ValueError('V8 步骤模型配置不匹配')
                sm.validate_row_image(s)
                record={'request_sha256':request_hash,'step':name,'payload':out}
                v7.write_json(loc,{**record,'checksum':v7.digest(record)},immutable=True)
                if name=='base':
                    new_attempts+=int(out['new_api_attempts'])
                    new_model_steps+=int(not out['historical'])
                elif name=='plan' or name.startswith('review_'):
                    new_attempts+=int(out['api_calls']);new_model_steps+=1
                elif name.startswith('tool_') or name=='core':new_tools+=1
                return out
            log(f'[{i+1}/{len(samples)}] {iid} · 基础 VLM + V7 核心视觉证据')
            be=step('base',{'baseline':conf},lambda:_base_state(s,provider,input_mode,conf,prior))
            _check_base_row(be['row'],s,conf)
            te=step('core',{'schema':schema},lambda:_core_state(s,schema))
            item=v7.create_item(be['row'],te['raw'],schema)
            states=controller.collect_paths(s,be['row'],item,provider,input_mode,variants,step,progress=log)
            features={k:fusion.validate_features(controller.features(states[k]),k) for k in variants}
            outcomes[iid]={'sample':s,'base':be,'core':te,'item':item,'states':states,'features':features}
            sm.validate_row_image(s);consecutive=0
        except Exception as exc:
            consecutive+=1;failures.append({'image_id':iid,'error':str(exc)})
            log('失败：'+iid+'：'+str(exc))
        if progress:progress(i+1,len(samples))
        if consecutive>=3:
            log('连续三张失败，暂停。相同实验 ID 可从已完成的步骤续跑。')
            break
    cumulative={'api_attempts_on_successful_steps':0,'model_steps':0,'unique_local_tool_steps':0,'invalid_checkpoint_records':0}
    counted=set()
    old_root=windows_extended(stage/'checkpoints')
    for cache_path in [*(stage/'checkpoints').glob('*.json'),*old_root.glob('*/*.json')]:
        try:
            rec=v7.load_json(cache_path)
            if rec.get('checksum')!=v7.digest({k:v for k,v in rec.items() if k!='checksum'}):
                raise ValueError('invalid checksum')
            if rec['request_sha256'] in counted:continue
            counted.add(rec['request_sha256'])
            name=rec['step'];data=rec['payload']
            if name=='base':
                cumulative['api_attempts_on_successful_steps']+=int(data['new_api_attempts'])
                cumulative['model_steps']+=int(not data['historical'])
            elif name=='plan' or name.startswith('review_'):
                cumulative['api_attempts_on_successful_steps']+=int(data['api_calls'])
                cumulative['model_steps']+=1
            elif name=='core' or name.startswith('tool_'):
                cumulative['unique_local_tool_steps']+=1
        except (OSError,ValueError,TypeError,KeyError):
            cumulative['invalid_checkpoint_records']+=1
    execution={'success':len(outcomes),'failed':len(failures),'failures':failures,'evidence_complete':len(outcomes),
               'pending':len(samples)-len(outcomes),'cache_step_hits':cache_hits,
               'new_model_steps_this_invocation':new_model_steps,'new_api_attempts_on_successful_steps':new_attempts,
               'new_local_tool_steps':new_tools,'cumulative_unique_successful_steps':cumulative,'baseline_reused_images':sum(x['base']['historical'] for x in outcomes.values()),
               'note':'成功步骤记录 API 尝试次数（含该步骤成功前重试）；完全失败的请求未计入。缓存和跨消融共享不重复付出。'}
    if cached_only:
        # A failed offline recovery must leave the original execution state intact.
        if len(outcomes)!=len(samples):
            detail='；'.join(f"{r['image_id']}: {r['error']}" for r in failures[:3])
            raise ValueError(f'离线发布未通过：仅 {len(outcomes)}/{len(samples)} 张证据通过检查。{detail}。本次未调用模型、未生成部分预测。')
        historical=signature['history_digest'] is not None
        if any(x['base']['historical']!=historical for x in outcomes.values()):
            raise ValueError('原始 Baseline 来源与步骤缓存不一致')
        if historical and v7.digest([outcomes[i]['base']['row'] for i in sorted(outcomes)])!=signature['history_digest']:
            raise ValueError('历史 Baseline 完整记录哈希不一致')
        execution['offline_publish']=True
    else:
        v7.write_json(stage/'status.json',execution)
    if len(outcomes)!=len(samples):
        status={'full_sample':full_metrics([],samples),'execution':{**execution,'success':0,'paused_reason':'证据尚未收齐，未执行 OOF/独立推理'}}
        return {k:([],status,_folder(run_name,k)) for k in variants}
    core=v7.make_bundle(conf,[outcomes[s['image_id']]['item'] for s in samples],schema,'live_collection',True)
    supplement={k:{s['image_id']:outcomes[s['image_id']]['features'][k] for s in samples} for k in variants}
    obj=fusion.bundle(core,supplement)
    v7.write_json(stage/'bundle.json',obj,immutable=True)
    log('所有图片与消融证据已收齐，执行 '+('论文分组五折 OOF' if model is None else '冻结模型独立预测'))
    report,pred=fusion.oof(obj) if model is None else fusion.test_frozen(obj,model)
    if model is None:
        frozen=fusion.fit_frozen(obj)
        v7.write_json(stage/'frozen_model.json',frozen,immutable=True)
    audit={'mode':mode,'independent_claim_allowed':False if model is None else None,
           'overlap_images':0,'overlap_papers':0,'paper_groups':report['paper_groups'],
           'fold_audit':report['fold_audit'],'hash_verification':'actual_frozen_image_bytes'}
    baseline_rows=[outcomes[s['image_id']]['base']['row'] for s in samples]
    baseline_dir=_folder(run_name,'baseline')
    bm=evaluate(baseline_rows)
    bm.update(full_sample=full_metrics(baseline_rows,samples),reused_history=execution['baseline_reused_images'])
    baseline_config={**conf,'v8_stage_run_id':run_name}
    behavior={'baseline':{'api_calls':sum(int(b.get('api_calls') or 1) for b in baseline_rows),
                          'optional_tool_calls':0,'review_rate':0.,'planning_calls':0,'review_calls':0}}
    all_rows={}
    for k in variants:
        rows=[]
        for p in pred[k]:
            x=outcomes[p['image_id']];s=x['sample'];b=x['base']['row'];state=x['states'][k];c=controller.logical_cost(state)
            trace={'global_vlm':{'prediction':b['prediction'],'ai_score':x['item']['baseline_score'],'reasoning':b.get('reasoning'),
                                 'source':'historical_baseline' if x['base']['historical'] else 'fresh_vlm'},
                   'visual_preprocess':x['core']['raw'],
                   'planning':state['planning'] if state['planning'] else {'enabled':False,'fixed_tools':state['initial_tools']},
                   'tools':state['tool_records'],'reflection':{'enabled':k in ('full','no_planning'),'gate_reasons':state['gate_reasons'],
                                                               'steps':state['reflection'],'terminal_reason':state['terminal_reason']},
                   'fusion_features':x['features'][k],
                   'decision':{'prediction':p['prediction'],'ai_score':p['ai_score'],'v7_anchor_score':p['v7_anchor_score'],
                               'residual_logit_adjustment':p['residual_logit_adjustment'],'core_contributions':p['core_contributions'],
                               'residual_contributions_before_clip':p['residual_contributions'],'fold':p['fold'],'threshold':.5,'evaluation_mode':mode}}
            rows.append({**s,**p,'provider':provider,'model':conf['model'],'input_mode':input_mode,
                         'prompt_version':AGENT_VERSION,'prompt_hash':PROMPT_HASH,'ablation':k,'threshold':.5,
                         'reasoning':f"{LABELS[k]} · V7 anchor={p['v7_anchor_score']:.4f} · logit correction={p['residual_logit_adjustment']:+.4f} · {state['terminal_reason']}",
                         'agent_trace':trace,'api_calls':int(b.get('api_calls') or 1)+c['api_calls'],
                         'prompt_tokens':(b.get('prompt_tokens') or 0)+c['prompt_tokens'],
                         'completion_tokens':(b.get('completion_tokens') or 0)+c['completion_tokens'],
                         'latency_s':round(x['base']['latency_s']+x['core']['latency_s']+c['latency_s'],4),
                         'optional_tool_calls':c['optional_tool_calls'],'planning_calls':c['planning_calls'],'review_calls':c['review_calls'],
                         'baseline_reused':x['base']['historical'],'stage_run_id':run_name})
        all_rows[k]=rows
        behavior[k]={'api_calls':sum(r['api_calls'] for r in rows),'optional_tool_calls':sum(r['optional_tool_calls'] for r in rows),
                     'planning_calls':sum(r['planning_calls'] for r in rows),'review_calls':sum(r['review_calls'] for r in rows),
                     'review_rate':sum(r['review_calls']>0 for r in rows)/len(rows),
                     'tool_distribution':dict(Counter(t['tool'] for r in rows for t in r['agent_trace']['tools'])),
                     'tool_path_distribution':dict(Counter('+'.join(t['tool'] for t in r['agent_trace']['tools']) or 'none' for r in rows)),
                     'terminal_reason_distribution':dict(Counter(r['agent_trace']['reflection']['terminal_reason'] for r in rows)),
                     'prompt_tokens':sum(r['prompt_tokens'] for r in rows),'completion_tokens':sum(r['completion_tokens'] for r in rows),
                     'logical_latency_s':round(sum(r['latency_s'] for r in rows),3)}
    report['agent_behavior']=behavior
    report['batch_execution']=execution
    results={}
    publications=[(baseline_dir,baseline_config,baseline_rows,bm)]
    for k,rows in all_rows.items():
        config={'method':'multi_agent','sample_set_id':sid,'provider':provider,'model':conf['model'],'input_mode':input_mode,
                'ablation':k,'prompt_version':AGENT_VERSION,'prompt_hash':PROMPT_HASH,'image_ids':conf['image_ids'],
                'threshold':.5,'evidence_profile_version':None,'evidence_profile_hash':None,
                'evaluation_audit':audit,'v8_stage_run_id':run_name,'v8_baseline_run':baseline_dir.name,
                'v8_schema':schema,'v8_protocol':fusion.PROTOCOL,'v8_bundle_sha256':obj['bundle_sha256'],
                'v8_frozen_model_sha256':model['model_sha256'] if model else None}
        metrics=evaluate(rows);metrics.update(full_sample=full_metrics(rows,samples),evaluation_audit=audit,
                   execution=execution,v8_report=report,v8_variant=k,baseline_run=baseline_dir.name,cost=behavior[k])
        folder=_folder(run_name,k)
        publications.append((folder,config,rows,metrics))
        results[k]=(rows,metrics,folder)
    if cached_only:
        # Check all existing outputs before writing. Do not replace complete runs.
        for folder,config,rows,metrics in publications:
            cp=folder/'config.json';pp=folder/'predictions.jsonl'
            if cp.is_file() and v7.load_json(cp)!=config:
                raise ValueError('已有结果配置不一致，拒绝覆盖：'+folder.name)
            if pp.is_file() and read_jsonl(pp)!=rows:
                raise ValueError('已有预测文件与缓存重建结果不一致，拒绝覆盖：'+folder.name)
        old_report=stage/'report.json'
        if old_report.is_file():
            previous=v7.load_json(old_report)
            if previous.get('bundle_sha256')!=report['bundle_sha256'] or previous.get('metrics')!=report['metrics']:
                raise ValueError('离线融合指标与历史报告不一致，请使用原运行依赖版本；拒绝发布')
            report_to_save=previous
        else:report_to_save=report
        for _,_,_,metrics in publications:
            if 'v8_report' in metrics:metrics['v8_report']=report_to_save
        paired_path=stage/'paired_predictions.csv'
        if paired_path.is_file():
            with paired_path.open(encoding='utf-8-sig',newline='') as f:
                previous_rows=list(csv.DictReader(f))
            if len(previous_rows)!=len(samples):raise ValueError('历史逐图预测表不完整')
            for i,row in enumerate(previous_rows):
                if row.get('image_id')!=pred['baseline'][i]['image_id'] or any(
                    int(row[k+'_prediction'])!=pred[k][i]['prediction'] or float(row[k+'_score'])!=pred[k][i]['ai_score'] for k in pred):
                    raise ValueError('离线融合预测与历史逐图表不一致，拒绝发布')
        if not all((stage/x).is_file() for x in ('report.json','metrics.csv','paired_predictions.csv')):
            _write_summary(stage,report_to_save,pred)
        if not (stage/'status.json').is_file() or v7.load_json(stage/'status.json').get('evidence_complete')!=len(samples):
            v7.write_json(stage/'status.json',execution)
        for folder,config,rows,metrics in publications:
            if not all((folder/x).is_file() for x in ('config.json','predictions.jsonl','metrics.json','errors.csv')):
                _save_rows(folder,config,rows,metrics)
        v7.write_json(stage/'publish_status.json',{'mode':'cached_only','run_id':run_name,'evidence_complete':len(samples),
            'new_model_steps':0,'new_api_attempts':0,'new_local_tool_steps':0,
            'published_runs':[folder.name for folder,_,_,_ in publications]})
    else:
        _write_summary(stage,report,pred)
        for folder,config,rows,metrics in publications:_save_rows(folder,config,rows,metrics)
    log('完成：原始 Baseline、V7 及 V8 各消融组。成功步骤新 API 尝试 '+str(new_attempts))
    return results

def publish_saved_run(run_name,progress=None,notify=None):
    """Recover a historical V8 batch using only its verified local cache."""
    _safe_name(run_name)
    stage=OUT/'v8_agent_runs'/run_name
    signature=v7.load_json(stage/'run_config.json')
    if (signature.get('runner')!=RUNNER_VERSION or signature.get('protocol')!=fusion.PROTOCOL
        or signature.get('agent_prompt_hash')!=PROMPT_HASH):
        raise ValueError('历史 V8 运行协议不兼容，请使用产生缓存的原始版本')
    conf=signature['baseline'];samples=sm.samples_for(conf['sample_set_id'],verify=True)
    model_path=None;model_sha=signature.get('frozen_model_sha256')
    if model_sha:
        for candidate in (OUT/'v8_agent_runs').glob('*/frozen_model.json'):
            try:
                if v7.load_json(candidate).get('model_sha256')==model_sha:
                    model_path=candidate;break
            except (OSError,ValueError,TypeError):continue
        if model_path is None:raise ValueError('未找到 Dataset B 原运行使用的冻结 A 模型，不能离线发布')
    return run_many(samples,conf['provider'],signature['variants'],run_name,progress=progress,notify=notify,
                    schema=signature['schema'],frozen_model_path=model_path,input_mode=conf['input_mode'],cached_only=True)

def run(samples,provider,input_mode,ablation,run_name,**kwargs):
    return run_many(samples,provider,[ablation],run_name,input_mode=input_mode,**kwargs)[ablation]

def main():
    import argparse
    p=argparse.ArgumentParser(description='Run V8 adaptive visual agent / paired ablations')
    p.add_argument('--provider',choices=['gpt','qwen'],default='gpt')
    p.add_argument('--input-mode',choices=v7.INPUT_MODES,default='image_only')
    p.add_argument('--run-id',required=True);p.add_argument('--sample-set-id')
    p.add_argument('--schema',choices=v7.SCHEMAS,default=v7.NATIVE)
    p.add_argument('--ablation',choices=ABLATIONS,default='full')
    p.add_argument('--batch',action='store_true')
    p.add_argument('--baseline-path');p.add_argument('--frozen-model')
    p.add_argument('--publish-saved',action='store_true',help='仅使用历史步骤缓存，0 API，发布最终结果')
    args=p.parse_args()
    if args.publish_saved:
        out=publish_saved_run(args.run_id)
        for name,(rows,m,folder) in out.items():print(name,m['full_sample'],folder)
        return
    sid=args.sample_set_id or sm.active_id()
    if not sid:p.error('请先激活统一冻结样本集')
    out=run_many(sm.samples_for(sid),args.provider,ABLATIONS if args.batch else [args.ablation],args.run_id,
                 schema=args.schema,frozen_model_path=args.frozen_model,baseline_path=args.baseline_path,input_mode=args.input_mode)
    for name,(rows,m,folder) in out.items():print(name,m['full_sample'],folder)
    if any(not x[0] for x in out.values()):raise SystemExit(2)

if __name__=='__main__':main()
