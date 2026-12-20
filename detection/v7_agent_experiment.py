"""V7 default Agent runner. Collect evidence once, automatically fit/evaluate by source group.
No manual V7 page, no V6 calls. Raw baseline and all ablations share exactly the same VLM scores.
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from . import v7
from .baseline import detect, model_settings, PROMPT_VERSION as BASE_VERSION, PROMPT_HASH as BASE_HASH
from .benchmark import OUT, read_jsonl
from .experiment import evaluate
from .sample_manager import require_frozen, validate_row_image
from .paired_evaluation import ai_score, full_metrics

AGENT_VERSION='v7_quantitative_agent'
ABLATIONS=('full','score_calibration','tool_only')
VARIANT_MAP={'full':'v7_fusion','score_calibration':'score_calibration','tool_only':'tool_only'}
RUNNER_VERSION='v7_agent_runner_v1'
# Constant recipe fingerprint. The specific schema/model/source and frozen OOF
# protocol are separately locked in config and report.
PROMPT_HASH=v7.digest({'runner':RUNNER_VERSION,'fusion':v7.VERSION,'protocol':v7.TRAINING_PROTOCOL,'base_prompt_hash':BASE_HASH})

def base_config(samples,provider,input_mode='image_only'):
    if input_mode not in v7.INPUT_MODES:raise ValueError('未知 V7 输入模式')
    return {'method':'baseline','sample_set_id':samples[0]['sample_set_id'],
            'provider':provider,'model':model_settings(provider)[2],'input_mode':input_mode,
            'prompt_version':BASE_VERSION,'prompt_hash':BASE_HASH,'image_ids':sorted(r['image_id'] for r in samples)}

def _safe_name(name):
    if not name or name in ('.','..') or not re.fullmatch('[A-Za-z0-9_.-]+',name):
        raise ValueError('实验 ID 只能为英文、数字、下划线、横线、点')
    return name

def _check_base_row(row,sample,conf):
    if v7.identity(row)!=v7.identity(sample) or not v7.same_input_text(row,sample,conf['input_mode']) or row.get('status')!='ok' or row.get('prediction') not in (0,1) or ai_score(row) is None:
        raise ValueError('Baseline 缓存身份/预测不匹配：'+sample['image_id'])
    if any(row.get(k)!=conf[k] for k in v7.BASE_KEYS):
        raise ValueError('Baseline 缓存模型或 Prompt 配置不匹配：'+sample['image_id'])

def _load_baseline(path,conf,samples):
    old,idx,_=v7.open_run(path,'baseline')
    if any(old.get(k)!=conf[k] for k in (*v7.BASE_KEYS,'sample_set_id','image_ids')):
        # image_ids order does not define content, compare IDs separately.
        if any(old.get(k)!=conf[k] for k in (*v7.BASE_KEYS,'sample_set_id')) or set(old['image_ids'])!=set(conf['image_ids']):
            raise ValueError('Baseline 不属于相同冻结样本集、基础模型或 Prompt')
    if set(idx)!=set(conf['image_ids']):raise ValueError('Baseline 没有覆盖完整冻结样本')
    for s in samples:_check_base_row(idx[s['image_id']],s,conf)
    return idx

def matching_baselines(samples,provider,input_mode='image_only'):
    """Return only complete same-set, same-model, same-prompt Baselines."""
    if not samples:return {}
    conf=base_config(samples,provider,input_mode)
    found={}
    for p in sorted((OUT/'runs').glob('*/config.json')):
        try:
            c=v7.load_json(p)
            if c.get('method')!='baseline' or c.get('sample_set_id')!=conf['sample_set_id']:continue
            _load_baseline(p.parent,conf,samples)
            found[p.parent.name]=p.parent
        except (OSError,ValueError,KeyError,TypeError):continue
    return found

def compatible_models(samples,provider,schema,input_mode='image_only'):
    if not samples:return {}
    conf=base_config(samples,provider,input_mode);base={k:conf[k] for k in v7.BASE_KEYS}
    found={}
    for p in sorted((OUT/'v7_agent_runs').glob('*/frozen_model.json')):
        try:
            m=v7.load_json(p)
            v7.validate_frozen_target(samples,m,schema,base,'actual_frozen_image_bytes')
            found[p.parent.name]=p
        except (OSError,ValueError,KeyError,TypeError):continue
    return found

def _cache_path(folder,kind,image_id):
    return folder/kind/(v7.digest(str(image_id))+'.json')

def _checked_cache(path,sample,conf,schema=None):
    if not path.exists():return None
    entry=v7.load_json(path)
    checksum=entry.get('checksum')
    if not checksum or checksum!=v7.digest({k:v for k,v in entry.items() if k!='checksum'}):
        raise ValueError('缓存内容校验失败：'+str(path))
    if entry.get('identity')!=v7.identity(sample):
        raise ValueError('缓存样本身份不匹配：'+sample['image_id'])
    if schema is None:
        _check_base_row(entry['row'],sample,conf)
    else:
        if entry.get('schema')!=schema:raise ValueError('工具缓存版本不匹配')
        v7.tool_features(entry['raw'],schema)
    return entry

def _checkpoint(path,obj):
    v7.write_json(path,{**obj,'checksum':v7.digest(obj)},immutable=True)

def _save_rows(folder, config, rows, metrics):
    folder.mkdir(parents=True,exist_ok=True)
    v7.write_json(folder/'config.json',config,immutable=True)
    # Atomic replacement, never append a second set of predictions on rerun.
    path=folder/'predictions.jsonl';tmp=folder/'predictions.jsonl.tmp'
    with tmp.open('w',encoding='utf-8') as f:
        for r in rows:f.write(v7.stable_json(r)+'\n')
    tmp.replace(path)
    v7.write_json(folder/'metrics.json',metrics)
    with (folder/'errors.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['image_id','paper_id','candidate_id','label','prediction','ablation','reasoning','image_path']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        writer.writerows(r for r in rows if r['label']!=r['prediction'])

def _execution(n,completed,skipped,new_calls,history,failures):
    return {'skipped':skipped,'failed':len(failures),'success':completed,'failures':failures,
            'pending':max(0,n-completed-len(failures)), 'new_api_calls_successful':new_calls,
            'baseline_reused_images':history}

def run_many(samples,provider,variants,run_name,progress=None,notify=None,
             schema=v7.NATIVE,frozen_model_path=None,baseline_path=None,input_mode='image_only'):
    """Return {variant: (rows, metrics, result folder)}. Single shared acquisition.
    Stage cache stores the successful VLM / tool halves independently for resume.
    No final predictions on partial features: avoid silent evaluation subset.
    """
    _safe_name(run_name)
    if input_mode not in v7.INPUT_MODES:raise ValueError('未知 V7 输入模式')
    variants=tuple(dict.fromkeys(variants))
    if not variants or any(x not in ABLATIONS for x in variants):raise ValueError('请选择 V7 有效消融方案')
    if schema not in v7.SCHEMAS:raise ValueError('未知 V7 视觉工具方案')
    sid,samples=require_frozen(samples)
    samples=sorted(samples,key=lambda r:r['image_id'])
    for s in samples:v7.validate_identity(s)
    if {s['label'] for s in samples}!={0,1}:raise ValueError('V7 要求 Human 与 AI 两类样本')
    datasets={s['dataset'] for s in samples}
    if len(datasets)!=1:raise ValueError('不能混合 Dataset A/B')
    dataset=next(iter(datasets));conf=base_config(samples,provider,input_mode)
    base={k:conf[k] for k in v7.BASE_KEYS}
    if dataset=='A':
        if frozen_model_path:raise ValueError('Dataset A 自动 OOF，无需选择冻结模型')
        v7.development_splits(samples)  # fail before spending API calls
        model=None
    elif dataset=='B':
        if not frozen_model_path:raise ValueError('Dataset B 需要先在 A 运行 V7 并选择已冻结的 A 模型')
        model=v7.load_json(frozen_model_path)
        v7.validate_frozen_target(samples,model,schema,base,'actual_frozen_image_bytes')
    else:raise ValueError('未知数据集')
    mode='development_oof' if model is None else 'dataset_b_frozen_test'
    stage=OUT/'v7_agent_runs'/run_name
    # Check result directory ownership before making any expensive calls.
    expected_names=[run_name+'_baseline']+[run_name if v=='full' else run_name+'_'+v for v in variants]
    for target in expected_names:
        target_path=OUT/'runs'/target
        existing=target_path/'config.json'
        if target_path.exists() and not existing.exists():
            raise ValueError('实验目录已存在但缺少配置，请使用新 ID：'+target)
        if existing.exists() and v7.load_json(existing).get('v7_stage_run_id')!=run_name:
            raise ValueError('实验 ID 与其他历史实验冲突，请使用新 ID：'+target)
    prior=None
    if baseline_path:
        prior=_load_baseline(baseline_path,conf,samples)
    signature={'runner':RUNNER_VERSION,'baseline':conf,'schema':schema,
               'input_source':str(Path(baseline_path).resolve()) if baseline_path else 'fresh_vlm',
               'input_baseline_digest':v7.digest([prior[k] for k in sorted(prior)]) if prior else None,
               'frozen_model_sha256':model['model_sha256'] if model else None,
               'evaluation_mode':mode,'protocol':v7.TRAINING_PROTOCOL}
    v7.write_json(stage/'run_config.json',signature,immutable=True)
    def log(msg):
        print('[V7 Agent] '+msg,flush=True)
        if notify:notify(msg)
    from .v7_tools import extract
    outcomes={};failures=[];skipped=new_calls=history=consecutive=0
    total=len(samples)
    for i,s in enumerate(samples):
        iid=s['image_id']
        try:
            validate_row_image(s)
            bp=_cache_path(stage,'vlm',iid);tp=_cache_path(stage,'tools',iid)
            be=_checked_cache(bp,s,conf);te=_checked_cache(tp,s,conf,schema)
            if be and te:skipped+=1
            log(f'[{i+1}/{total}] {iid} · '+('读取缓存' if be and te else '提取视觉证据'))
            if be is None:
                if prior is not None:
                    row={**prior[iid],**s,'reused_from':str(Path(baseline_path).name)}
                    hist=True;elapsed=0.
                else:
                    t=time.monotonic()
                    # Never pass labels, generator IDs or other metadata. Caption/context only in context-aware mode.
                    data=detect(v7.vlm_input(s,input_mode),provider,input_mode)
                    elapsed=round(time.monotonic()-t,4)
                    row={**s,**data,'status':'ok','latency_s':elapsed}
                    hist=False;new_calls+=int(data.get('api_calls') or 1)
                validate_row_image(s)
                _check_base_row(row,s,conf)
                be={'identity':v7.identity(s),'row':row,'historical':hist,'latency_s':elapsed}
                _checkpoint(bp,be)
            if be['historical']:history+=1
            if te is None:
                t=time.monotonic();raw=extract(s['image_path'],schema)
                elapsed=round(time.monotonic()-t,4)
                validate_row_image(s);v7.tool_features(raw,schema)
                te={'identity':v7.identity(s),'schema':schema,'raw':raw,'latency_s':elapsed}
                _checkpoint(tp,te)
            validate_row_image(s)
            item=v7.create_item(be['row'],te['raw'],schema)
            outcomes[iid]=(s,be,te,item)
            consecutive=0
        except Exception as e:
            consecutive+=1;failures.append({'image_id':iid,'error':str(e)})
            log(f'失败：{iid}：{e}')
        if progress:progress(i+1,total)
        if consecutive>=3:log('连续三张失败，暂停；相同实验 ID 可续跑');break
    execution=_execution(total,len(outcomes),skipped,new_calls,history,failures)
    v7.write_json(stage/'status.json',execution)
    def variant_folder(v):return OUT/'runs'/(run_name if v=='full' else run_name+'_'+v)
    if len(outcomes)!=total:
        # No misleading partial OOF result. Existing Stage cache is resumable.
        status={'execution':{**execution,'success':0,'evidence_complete':len(outcomes),
                              'pending':total,'paused_reason':'特征尚未收齐，尚未执行融合'},
                             'full_sample':full_metrics([],samples)}
        return {v:([],status,variant_folder(v)) for v in variants}
    log('全部样本证据采集完成，执行'+('论文分组五折 OOF' if model is None else '冻结 A 模型独立推理'))
    bundle=v7.make_bundle(conf,[x[3] for x in outcomes.values()],schema,'live_collection',True)
    report,pred=v7.oof(bundle) if model is None else v7.test_frozen(bundle,model)
    # Shared evaluation artifacts and frozen A parameters; no manual train page.
    v7.export_report(stage,bundle,report,pred,freeze_model=model is None)
    audit={'mode':mode,'independent_claim_allowed':False if model is None else None,
           'overlap_images':0,'overlap_papers':0,'paper_groups':report['paper_groups'],
           'fold_audit':report['fold_audit'],'hash_verification':bundle['hash_verification']}
    # Exact raw VLM comparator from this run. It is a normal baseline run.
    baseline_dir=OUT/'runs'/(run_name+'_baseline')
    raw_rows=[outcomes[s['image_id']][1]['row'] for s in samples]
    raw_metrics=evaluate(raw_rows);raw_metrics['full_sample']=full_metrics(raw_rows,samples)
    raw_metrics['reused_history']=history
    _save_rows(baseline_dir,{**conf,'v7_stage_run_id':run_name},raw_rows,raw_metrics)
    results={}
    for variant in variants:
        name=VARIANT_MAP[variant];rows=[]
        for r in pred[name]:
            s,be,te,item=outcomes[r['image_id']]
            b=be['row'];use_vlm=variant!='tool_only';use_tools=variant!='score_calibration'
            trace={'decision':{'ai_score':r['ai_score'],'prediction':r['prediction'],'threshold':v7.THRESHOLD,
                               'fold':r['fold'],'evaluation_mode':mode,'evidence_contributions':r['evidence_contributions'],
                               'note':'logit 加性贡献，仅解释融合模型；分数不是经验证的概率'},
                   'fusion_features':{x['feature']:x['value'] for x in r['evidence_contributions']}}
            if use_vlm:trace['global_vlm']={'prediction':b['prediction'],'confidence':b['confidence'],'ai_score':item['baseline_score'],'reasoning':b.get('reasoning'),'raw_response':b.get('raw_response'),'source':'historical_baseline' if be['historical'] else 'fresh_vlm'}
            if use_tools:trace['visual_preprocess']=te['raw']
            api_calls=int(b.get('api_calls') or 1) if use_vlm else 0
            reasoning=f"V7 {variant}：AI Score={r['ai_score']:.4f}，固定阈值 0.5，"+('按论文分组 OOF 测试折预测' if model is None else '冻结 A 模型预测')
            rows.append({**s,**r,'provider':provider,'model':conf['model'],'input_mode':input_mode,
                         'prompt_version':AGENT_VERSION,'prompt_hash':PROMPT_HASH,'ablation':variant,'threshold':.5,
                         'reasoning':reasoning,'agent_trace':trace,'api_calls':api_calls,
                         'prompt_tokens':(b.get('prompt_tokens') or 0) if use_vlm else 0,
                         'completion_tokens':(b.get('completion_tokens') or 0) if use_vlm else 0,
                         'latency_s':round((be['latency_s'] if use_vlm else 0)+(te['latency_s'] if use_tools else 0),4),
                         'baseline_reused':be['historical'],'stage_run_id':run_name})
        config={'method':'multi_agent','sample_set_id':sid,'provider':provider,'model':conf['model'],
                'input_mode':input_mode,'ablation':variant,'prompt_version':AGENT_VERSION,'prompt_hash':PROMPT_HASH,
                'image_ids':conf['image_ids'],'threshold':.5,'evidence_profile_version':None,'evidence_profile_hash':None,
                'evaluation_audit':audit,'v7_schema':schema,'v7_protocol':v7.TRAINING_PROTOCOL,
                'v7_bundle_sha256':bundle['bundle_sha256'],'v7_frozen_model_sha256':model['model_sha256'] if model else None,
                'v7_stage_run_id':run_name,'v7_baseline_run':baseline_dir.name}
        m=evaluate(rows)
        m.update(full_sample=full_metrics(rows,samples),evaluation_audit=audit,execution=execution,
                 v7_report=report, v7_variant=name, baseline_run=baseline_dir.name,
                 cost={'total_api_calls':sum(r['api_calls'] for r in rows),'new_successful_api_calls_this_batch':new_calls,
                       'note':'total_api_calls 为单方案逻辑调用次数（历史复用/共享消融不重复调用）；batch 新调用不含失败重试',
                       'prompt_tokens':sum(r['prompt_tokens'] for r in rows),'completion_tokens':sum(r['completion_tokens'] for r in rows),
                       'total_latency_s':round(sum(r['latency_s'] for r in rows),3)})
        folder=variant_folder(variant)
        _save_rows(folder,config,rows,m)
        results[variant]=(rows,m,folder)
    log('完成，Agent 与同次 Baseline 已保存；新成功 API 调用 '+str(new_calls))
    return results

def run(samples,provider,input_mode,ablation,run_name,progress=None,notify=None,**kwargs):
    return run_many(samples,provider,[ablation],run_name,progress,notify,input_mode=input_mode,**kwargs)[ablation]

def main():
    import argparse
    from .sample_manager import active_id,samples_for
    p=argparse.ArgumentParser(description='Run the integrated V7 Agent in Image Only or Caption-Context mode')
    p.add_argument('--provider',choices=['gpt','qwen'],default='gpt')
    p.add_argument('--input-mode',choices=v7.INPUT_MODES,default='image_only')
    p.add_argument('--run-id',required=True)
    p.add_argument('--sample-set-id',help='默认使用已激活的统一实验样本集')
    p.add_argument('--schema',choices=v7.SCHEMAS,default=v7.NATIVE)
    p.add_argument('--ablation',choices=ABLATIONS,default='full')
    p.add_argument('--batch',action='store_true',help='一次采集并输出所有三个消融方案')
    p.add_argument('--baseline-path',help='可选：完全匹配的历史 Baseline 目录；默认重新调用模型')
    p.add_argument('--frozen-model',help='Dataset B 必填：A 运行自动生成的 frozen_model.json')
    args=p.parse_args();sid=args.sample_set_id or active_id()
    if not sid:p.error('请先创建并激活统一实验样本集，或指定 --sample-set-id')
    outputs=run_many(samples_for(sid),args.provider,ABLATIONS if args.batch else [args.ablation],args.run_id,
                     schema=args.schema, frozen_model_path=args.frozen_model,baseline_path=args.baseline_path,input_mode=args.input_mode)
    for name,(rows,m,folder) in outputs.items():
        print(name,m['full_sample'],folder)
    if any(not x[0] for x in outputs.values()):raise SystemExit(2)

if __name__=='__main__':main()
