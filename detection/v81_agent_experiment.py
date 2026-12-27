"""Resumable V8.1 runner. Phase 1: fixed evidence, phase 2: nested gate and blind
reviews, phase 3: grouped fusion. Legacy V8 is untouched."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from . import v7,v8_agent as old_ctrl,v8_agent_experiment as old,v81_agent as ctrl,v81_fusion as fusion,sample_manager as sm
from .benchmark import OUT,read_jsonl
from .experiment import evaluate
from .paired_evaluation import full_metrics
from .v7_agent_experiment import _safe_name,_check_base_row,_save_rows
from .portable_paths import flat_checkpoint,path_preflight

AGENT_VERSION='v81_conflict_visual_agent'
RUNNER_VERSION='v81_agent_runner_v1'
ABLATIONS=ctrl.ABLATIONS
LABELS=ctrl.LABELS
PROMPT_HASH=v7.digest({'runner':RUNNER_VERSION,'protocol':fusion.PROTOCOL,'base_prompt':old.BASE_HASH})
STAGE_DIR='v81_agent_runs'

def _folder(name,variant):
    return OUT/'runs'/(name if variant=='full' else name+'_'+variant)

def run_many(samples,provider,variants,run_name,progress=None,notify=None,schema=v7.NATIVE,
             frozen_model_path=None,baseline_path=None,input_mode='image_only',cached_only=False):
    _safe_name(run_name);stage=OUT/STAGE_DIR/run_name
    if any((OUT/d/run_name/'run_config.json').is_file() for d in ('v8_agent_runs','v82_agent_runs')):raise ValueError('此 ID 属于其他 Agent 版本，请使用新 V8.1 ID')
    saved=v7.load_json(stage/'run_config.json') if cached_only else None
    requested=set(variants)
    if not requested or not requested<=set(ABLATIONS):raise ValueError('未知 V8.1 消融配置')
    variants=tuple(v for v in ABLATIONS if v in requested|{'v7'})
    sid,samples=sm.require_frozen(samples);samples=sorted(samples,key=lambda r:r['image_id'])
    from .fixed_cohort import input_ready
    input_ready(samples,input_mode)
    for s in samples:v7.validate_identity(s)
    if len({s['dataset'] for s in samples})!=1 or {s['label'] for s in samples}!={0,1}:raise ValueError('需同一数据集且包含两类')
    if schema not in v7.SCHEMAS:raise ValueError('未知核心特征版本')
    conf=old.base_config(samples,provider,input_mode,model_id=saved['baseline']['model'] if saved else None)
    base={k:conf[k] for k in v7.BASE_KEYS};dataset=samples[0]['dataset']
    if dataset=='A':
        if frozen_model_path:raise ValueError('A 使用嵌套分组 OOF，不能加载冻结模型')
        import numpy as np
        from sklearn.model_selection import StratifiedGroupKFold
        y,splits,_,_=v7.development_splits(samples);groups=v7.group_ids(samples)
        for tr,te in splits:
            if len(set(groups[tr]))<fusion.PROTOCOL['inner_folds']:raise ValueError('嵌套训练折的独立分组数量不足')
            inner=StratifiedGroupKFold(n_splits=fusion.PROTOCOL['inner_folds'],shuffle=True,random_state=v7.SEED)
            for a,b in inner.split(np.zeros((len(tr),1)),y[tr],groups[tr]):
                if set(y[tr[a]])!={0,1} or set(groups[tr[a]])&set(groups[tr[b]]):raise ValueError('嵌套分组训练不满足类别/隔离要求')
        model=None
    elif dataset=='B':
        if not frozen_model_path:raise ValueError('B 必须使用独立的 A 冻结 V8.1 模型')
        model=v7.load_json(frozen_model_path);fusion.validate_target(samples,model,schema,base,variants)
    else:raise ValueError('未知数据集')
    mode='development_nested_oof' if model is None else 'dataset_b_frozen_test'
    targets=[_folder(run_name,k) for k in ('baseline',*variants)]
    path_preflight([flat_checkpoint(stage,'example','example'),stage/'frozen_model.json',*[p/'predictions.jsonl' for p in targets]])
    for p in targets:
        if p.exists() and any(p.iterdir()):
            if not (p/'config.json').is_file() or v7.load_json(p/'config.json').get('v81_stage_run_id')!=run_name:raise ValueError('结果 ID 与其他实验冲突：'+p.name)
    prior=old.load_history(baseline_path,conf,samples) if baseline_path and not cached_only else None
    signature={'runner':RUNNER_VERSION,'baseline':conf,'schema':schema,'variants':list(variants),
               'protocol':fusion.PROTOCOL,'agent_prompt_hash':PROMPT_HASH,'evaluation_mode':mode,
               'baseline_source':saved['baseline_source'] if saved else str(Path(baseline_path).resolve()) if baseline_path else 'fresh_vlm',
               'history_digest':saved['history_digest'] if saved else v7.digest([prior[k] for k in sorted(prior)]) if prior else None,
               'frozen_model_sha256':model['model_sha256'] if model else None,
               'context_input_digest':v7.digest([v7.context_input_sha256(s) for s in samples]) if input_mode=='context_aware' else None}
    if saved and saved!=signature:raise ValueError('历史 V8.1 协议/配置不匹配')
    v7.write_json(stage/'run_config.json',signature,immutable=True)
    new={'new_model_steps_this_invocation':0,'new_api_attempts_on_successful_steps':0,'new_local_tool_steps':0,'cache_step_hits':0}
    outcomes={};failures=[];done=0;consecutive=0;n=len(samples)
    def log(x):
        print('[V8.1] '+str(x),flush=True)
        if notify:notify(str(x))
    def step_for(s):
        def step(name,request,producer):
            request_hash=v7.digest({'run':signature,'identity':v7.identity(s),'step':name,'request':request})
            path=flat_checkpoint(stage,s['image_id'],name)
            if path.exists():
                rec=v7.load_json(path)
                if rec.get('checksum')!=v7.digest({k:v for k,v in rec.items() if k!='checksum'}) or rec.get('request_sha256')!=request_hash:raise ValueError('V8.1 缓存校验失败：'+name)
                out=rec['payload'];new['cache_step_hits']+=1
            else:
                if cached_only:raise ValueError('离线恢复缺少缓存：'+name)
                sm.validate_row_image(s);out=producer();sm.validate_row_image(s)
                if name=='plan' or name.startswith('review_'):
                    if out.get('provider')!=provider or out.get('model')!=conf['model']:raise ValueError('Agent 模型配置不匹配')
                    new['new_model_steps_this_invocation']+=1;new['new_api_attempts_on_successful_steps']+=int(out['api_calls'])
                elif name=='base':
                    new['new_model_steps_this_invocation']+=int(not out['historical']);new['new_api_attempts_on_successful_steps']+=int(out['new_api_attempts'])
                else:new['new_local_tool_steps']+=1
                rec={'request_sha256':request_hash,'step':name,'payload':out}
                v7.write_json(path,{**rec,'checksum':v7.digest(rec)},immutable=True)
            if name=='plan' or name.startswith('review_'):
                if out.get('provider')!=provider or out.get('model')!=conf['model']:raise ValueError('缓存模型不匹配')
            return out
        return step
    def status(phase,complete):
        cumulative={'model_steps':0,'api_attempts_on_successful_steps':0,'unique_local_tool_steps':0}
        for path in (stage/'checkpoints').glob('*.json'):
            rec=v7.load_json(path)
            if rec.get('checksum')!=v7.digest({k:v for k,v in rec.items() if k!='checksum'}):raise ValueError('缓存校验失败')
            name=rec['step'];o=rec['payload']
            if name=='base':
                cumulative['model_steps']+=int(not o['historical']);cumulative['api_attempts_on_successful_steps']+=o['new_api_attempts']
            elif name=='plan' or name.startswith('review_'):
                cumulative['model_steps']+=1;cumulative['api_attempts_on_successful_steps']+=o['api_calls']
            else:cumulative['unique_local_tool_steps']+=1
        return {**new,'phase':phase,'success':complete,'evidence_complete':complete,'failed':len(failures),'failures':failures,
            'pending':n-complete,'baseline_reused_images':sum(o['base']['historical'] for o in outcomes.values()),
            'cumulative_unique_successful_steps':cumulative,'note':'实际采集费用含嵌套训练所需的并集；各组 cost 是 OOF 预测路径逻辑开销。失败请求可能计费。'}
    def incomplete(phase,complete):
        ex=status(phase,complete)
        if cached_only:raise ValueError('离线恢复失败：'+str(failures[:3]))
        v7.write_json(stage/'status.json',ex)
        return {k:([],{'execution':ex,'full_sample':full_metrics([],samples)},_folder(run_name,k)) for k in variants}
    for i,s in enumerate(samples):
        iid=s['image_id']
        try:
            sm.validate_row_image(s);step=step_for(s)
            log(f'阶段 1/2 {i+1}/{n}：初始判断、核心特征和工具规划')
            b=step('base',{'baseline':conf},lambda:old._base_state(s,provider,input_mode,conf,prior))
            _check_base_row(b['row'],s,conf)
            raw=step('core',{'schema':schema},lambda:old._core_state(s,schema))
            item=v7.create_item(b['row'],raw['raw'],schema)
            initial=ctrl.initial(s,b['row'],item,provider,input_mode,variants,step,notify=log)
            outcomes[iid]={'sample':s,'base':b,'core':raw,'item':item,'initial':initial,'reviewed':{}}
            sm.validate_row_image(s);consecutive=0
        except Exception as exc:
            failures.append({'image_id':iid,'phase':'initial','error':str(exc)});consecutive+=1;log(str(exc))
        if progress:progress(i+1,2*n)
        if consecutive>=3:break
    if len(outcomes)!=n:return incomplete('initial',0)
    if cached_only and signature['history_digest'] and v7.digest([outcomes[i]['base']['row'] for i in sorted(outcomes)])!=signature['history_digest']:raise ValueError('历史 Baseline 完整记录哈希不一致')
    core=v7.make_bundle(conf,[outcomes[s['image_id']]['item'] for s in samples],schema,'live_collection',True)
    prepared=fusion.prepare(core,model)
    required=fusion.required_reviews(prepared,outcomes,variants)
    consecutive=0
    for i,s in enumerate(samples):
        iid=s['image_id'];o=outcomes[iid]
        try:
            sm.validate_row_image(s);step=step_for(s)
            log(f'阶段 2/2 {i+1}/{n}：冲突门控及独立复核')
            for kind in sorted(required[iid]):
                o['reviewed'][kind]=ctrl.review(s,o['item'],provider,input_mode,o['initial'][kind],kind,step,notify=log)
            sm.validate_row_image(s);done+=1;consecutive=0
        except Exception as exc:
            failures.append({'image_id':iid,'phase':'review','error':str(exc)});consecutive+=1;log(str(exc))
        if progress:progress(n+i+1,2*n)
        if consecutive>=3:break
    if done!=n:return incomplete('review',done)
    execution=status('evidence_complete',n)
    if not cached_only:v7.write_json(stage/'status.json',execution)
    # Hash actual collected dynamic evidence; no stored per-image labels sent to models.
    obj={'version':fusion.VERSION,'protocol':fusion.PROTOCOL,'core':core,'variants':list(variants),
         'collected':{i:{'initial':o['initial'],'reviewed':o['reviewed']} for i,o in outcomes.items()}}
    obj['bundle_sha256']=v7.digest(obj)
    v7.write_json(stage/'bundle.json',obj,immutable=True)
    report,pred,states,frozen=fusion.evaluate(core,prepared,outcomes,variants,model)
    report['bundle_sha256']=obj['bundle_sha256']
    if model is not None:
        report.update(model_sha256=model['model_sha256'],training_sample_set_id=model['training_sample_set_id'],
                      source_overlap={'image_id':0,'image_sha256':0,'paper_id':0,'candidate_id':0})
    if frozen:
        frozen={**{k:v for k,v in frozen.items() if k!='model_sha256'},'training_evidence_sha256':obj['bundle_sha256']}
        frozen['model_sha256']=v7.digest(frozen)
        v7.write_json(stage/'frozen_model.json',frozen,immutable=True)
    baseline_rows=[outcomes[s['image_id']]['base']['row'] for s in samples]
    base_dir=_folder(run_name,'baseline')
    behavior={'baseline':{'api_calls':sum(int(b.get('api_calls') or 1) for b in baseline_rows),'optional_tool_calls':0,'review_rate':0.,'planning_calls':0,'review_calls':0}}
    all_rows={}
    for k in variants:
        rows=[]
        for i,p in enumerate(pred[k]):
            o=outcomes[p['image_id']];s=o['sample'];b=o['base']['row'];state=states[k][i];c=old_ctrl.logical_cost(state)
            trace={'global_vlm':{'prediction':b['prediction'],'ai_score':o['item']['baseline_score'],'reasoning':b.get('reasoning'),'source':'historical_baseline' if o['base']['historical'] else 'fresh_vlm'},
                   'visual_preprocess':o['core']['raw'],'planning':state['planning'] or {'enabled':False,'fixed_tools':state['initial_tools']},
                   'tools':state['tool_records'],'reflection':{'enabled':k in ('full','no_planning','no_conflict_gate'),'independent':True,
                   'gate_reasons':state['gate_reasons'],'steps':state['reflection'],'terminal_reason':state['terminal_reason']},
                   'fusion_features':ctrl.features(state,o['item']['baseline_score']),
                   'decision':{'prediction':p['prediction'],'ai_score':p['ai_score'],'v7_anchor_score':p['v7_anchor_score'],
                               'residual_logit_adjustment':p['residual_logit_adjustment'],'core_contributions':p['core_contributions'],
                               'residual_contributions_before_clip':p['residual_contributions'],'fold':p['fold'],'threshold':.5,'evaluation_mode':mode}}
            rows.append({**s,**p,'provider':provider,'model':conf['model'],'input_mode':input_mode,'prompt_version':AGENT_VERSION,'prompt_hash':PROMPT_HASH,
                         'ablation':k,'threshold':.5,'reasoning':f"{LABELS[k]} · anchor={p['v7_anchor_score']:.4f} · residual={p['residual_logit_adjustment']:+.4f} · {state['terminal_reason']}",
                         'agent_trace':trace,'api_calls':int(b.get('api_calls') or 1)+c['api_calls'],'prompt_tokens':(b.get('prompt_tokens') or 0)+c['prompt_tokens'],
                         'completion_tokens':(b.get('completion_tokens') or 0)+c['completion_tokens'],'latency_s':round(o['base']['latency_s']+o['core']['latency_s']+c['latency_s'],4),
                         'optional_tool_calls':c['optional_tool_calls'],'planning_calls':c['planning_calls'],'review_calls':c['review_calls'],
                         'baseline_reused':o['base']['historical'],'stage_run_id':run_name})
        all_rows[k]=rows
        behavior[k]={'api_calls':sum(r['api_calls'] for r in rows),'optional_tool_calls':sum(r['optional_tool_calls'] for r in rows),
                     'planning_calls':sum(r['planning_calls'] for r in rows),'review_calls':sum(r['review_calls'] for r in rows),
                     'review_rate':sum(r['review_calls']>0 for r in rows)/n,
                     'tool_path_distribution':dict(Counter('+'.join(t['tool'] for t in r['agent_trace']['tools']) or 'none' for r in rows)),
                     'gate_reason_distribution':dict(Counter(f for r in rows for f in r['agent_trace']['reflection']['gate_reasons'])),
                     'terminal_reason_distribution':dict(Counter(r['agent_trace']['reflection']['terminal_reason'] for r in rows)),
                     'prompt_tokens':sum(r['prompt_tokens'] for r in rows),'completion_tokens':sum(r['completion_tokens'] for r in rows),
                     'logical_latency_s':round(sum(r['latency_s'] for r in rows),3)}
    report['agent_behavior']=behavior;report['batch_execution']=execution
    audit={'mode':mode,'independent_claim_allowed':False if model is None else None,'fold_audit':report['fold_audit'],
           'paper_groups':report['paper_groups'],'hash_verification':'actual_frozen_image_bytes','nested_gate':model is None}
    bm=evaluate(baseline_rows);bm.update(full_sample=full_metrics(baseline_rows,samples),reused_history=execution['baseline_reused_images'])
    publications=[(base_dir,{**conf,'v8_stage_run_id':run_name,'v81_stage_run_id':run_name},baseline_rows,bm)]
    result={}
    for k,rows in all_rows.items():
        cfg={'method':'multi_agent','sample_set_id':sid,'provider':provider,'model':conf['model'],'input_mode':input_mode,'ablation':k,
             'prompt_version':AGENT_VERSION,'prompt_hash':PROMPT_HASH,'image_ids':conf['image_ids'],'threshold':.5,
             'evaluation_audit':audit,'v8_stage_run_id':run_name,'v81_stage_run_id':run_name,'v8_baseline_run':base_dir.name,
             'v8_schema':schema,'v8_protocol':fusion.PROTOCOL,'v8_bundle_sha256':obj['bundle_sha256'],'v8_frozen_model_sha256':model['model_sha256'] if model else None}
        m=evaluate(rows);m.update(full_sample=full_metrics(rows,samples),evaluation_audit=audit,execution=execution,v8_report=report,v8_variant=k,baseline_run=base_dir.name,cost=behavior[k])
        folder=_folder(run_name,k);publications.append((folder,cfg,rows,m));result[k]=(rows,m,folder)
    # Refuse to overwrite conflicting results, including partial previous publications.
    for folder,cfg,rows,m in publications:
        if (folder/'config.json').is_file() and v7.load_json(folder/'config.json')!=cfg:raise ValueError('已有配置不一致：'+folder.name)
        if (folder/'predictions.jsonl').is_file() and read_jsonl(folder/'predictions.jsonl')!=rows:raise ValueError('已有预测不一致：'+folder.name)
    old_report=stage/'report.json'
    if old_report.is_file():
        previous=v7.load_json(old_report)
        if previous['bundle_sha256']!=report['bundle_sha256'] or previous['metrics']!=report['metrics']:raise ValueError('已有报告与重建结果不一致')
        report=previous
        for _,_,_,m in publications:
            if 'v8_report' in m:m['v8_report']=report;m['execution']=report['batch_execution']
    old._write_summary(stage,report,pred)
    for folder,cfg,rows,m in publications:
        if not all((folder/f).is_file() for f in ('config.json','predictions.jsonl','metrics.json','errors.csv')):_save_rows(folder,cfg,rows,m)
    log('V8.1 完成：全样本预测已保存。')
    return result

def publish_saved_run(name,progress=None,notify=None):
    _safe_name(name);sig=v7.load_json(OUT/STAGE_DIR/name/'run_config.json')
    if sig.get('runner')!=RUNNER_VERSION or sig.get('protocol')!=fusion.PROTOCOL:raise ValueError('不兼容的 V8.1 协议')
    conf=sig['baseline'];samples=sm.samples_for(conf['sample_set_id'],verify=True)
    model_path=None
    if sig.get('frozen_model_sha256'):
        for p in (OUT/STAGE_DIR).glob('*/frozen_model.json'):
            if v7.load_json(p).get('model_sha256')==sig['frozen_model_sha256']:model_path=p;break
        if model_path is None:raise ValueError('缺少原冻结模型')
    return run_many(samples,conf['provider'],sig['variants'],name,progress,notify,schema=sig['schema'],frozen_model_path=model_path,input_mode=conf['input_mode'],cached_only=True)

def main():
    import argparse
    ap=argparse.ArgumentParser(description='V8.1 nested conflict agent')
    ap.add_argument('--run-id',required=True);ap.add_argument('--provider',choices=['gpt','qwen'],default='gpt')
    ap.add_argument('--input-mode',choices=v7.INPUT_MODES,default='image_only')
    ap.add_argument('--sample-set');ap.add_argument('--baseline-path');ap.add_argument('--frozen-model');ap.add_argument('--batch',action='store_true');ap.add_argument('--publish-saved',action='store_true')
    a=ap.parse_args()
    if a.publish_saved:publish_saved_run(a.run_id);return
    if a.sample_set:samples=sm.samples_for(a.sample_set,verify=True)
    else:
        from .fixed_cohort import resolve
        samples=resolve(verify=True)
    result=run_many(samples,a.provider,ABLATIONS if a.batch else ('full',),a.run_id,baseline_path=a.baseline_path,input_mode=a.input_mode,frozen_model_path=a.frozen_model)
    if not result['full'][0]:raise SystemExit(2)
if __name__=='__main__':main()
