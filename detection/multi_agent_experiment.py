"""Resumable, configuration-locked agent/ablation experiments."""
import csv, hashlib, json, time, traceback
from pathlib import Path
from .benchmark import OUT, read_jsonl
from .experiment import evaluate
from .sample_manager import require_frozen,validate_row_image
from .paired_evaluation import full_metrics
from .multi_agent import MultiAgentDetector, PROMPT_VERSION, prompt_hash

def run(samples,provider,input_mode,ablation,run_name,progress=None,evidence_profile_version=None,notify=None,evaluation_mode="strict",prompt_version=PROMPT_VERSION,threshold=.5,replay=None,pause_on_collapse=True,v7_schema=None,v7_model_path=None,v7_baseline_path=None,v8_schema=None,v8_model_path=None,v8_baseline_path=None):
    if prompt_version=='v8_adaptive_visual_agent':
        from .v8_agent_experiment import run as run_v8
        from .v7 import NATIVE
        if evidence_profile_version or replay is not None or threshold!=.5:
            raise ValueError('V8 使用固定协议，禁止 V6 Profile/重放或手动阈值')
        return run_v8(samples,provider,input_mode,ablation,run_name,progress=progress,notify=notify,
                      schema=v8_schema or NATIVE,frozen_model_path=v8_model_path,baseline_path=v8_baseline_path)
    if prompt_version=='v7_quantitative_agent':
        from .v7_agent_experiment import run as run_v7
        from .v7 import NATIVE
        if evidence_profile_version or replay is not None or threshold!=.5:
            raise ValueError('V7 使用固定量化特征和阈值，不接受 V6 Profile/重放或手动阈值')
        return run_v7(samples,provider,input_mode,ablation,run_name,progress,notify,
                      schema=v7_schema or NATIVE, frozen_model_path=v7_model_path,baseline_path=v7_baseline_path)
    sid,samples=require_frozen(samples)
    def log(msg):
        print(f"[Multi-Agent] {msg}",flush=True)
        if notify: notify(msg)
    if not run_name or run_name in ('.','..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in run_name):
        raise ValueError('Unsafe run name')
    folder=OUT/'runs'/run_name;folder.mkdir(parents=True,exist_ok=True)
    from .evidence_profile import load_profile,profile_hash
    profile=load_profile(evidence_profile_version) if evidence_profile_version else None
    from .heldout import evaluation_audit
    audit=evaluation_audit(profile,samples,evaluation_mode)
    log(f"Evaluation audit: {audit}")
    detector=MultiAgentDetector(provider,input_mode,ablation,evidence_profile=profile,prompt_version=prompt_version,threshold=threshold)
    config={'sample_set_id':sid,'method':'multi_agent','provider':provider,'input_mode':input_mode,'ablation':ablation,
            'model':detector.model,'prompt_version':prompt_version,'prompt_hash':prompt_hash(prompt_version),
            'evidence_profile_version':evidence_profile_version,'evidence_profile_hash':profile_hash(profile) if profile else None,'image_ids':sorted(str(s['image_id']) for s in samples)}
    if prompt_version!='five_role_v4':config['threshold']=threshold
    config['evaluation_audit']=audit
    if replay is not None:
        if prompt_version!='five_role_v6':raise ValueError('Replay requires V6')
        config['replay_hash']=hashlib.sha256(json.dumps(replay,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if prompt_version=='five_role_v6':config['pause_on_collapse']=pause_on_collapse
    cp=folder/'config.json'
    if cp.exists() and json.loads(cp.read_text(encoding='utf-8'))!=config:
        raise ValueError('Run ID already used with different configuration')
    cp.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    path=folder/'predictions.jsonl'
    expected={r['image_id']:r for r in samples}
    previous={r['image_id']:r for r in read_jsonl(path) if r.get('status')=='ok' and r.get('sample_set_id')==sid and r['image_id'] in expected and r.get('image_sha256')==expected[r['image_id']]['image_sha256']}
    failures=[]; consecutive_failures=0; paused_reason=None
    skipped=sum(s['image_id'] in previous for s in samples)
    log(f"模型：{detector.model}；总数：{len(samples)}；缓存跳过：{skipped}；待执行：{len(samples)-skipped}")
    for i,s in enumerate(samples):
        if s['image_id'] not in previous:
            try:
                log(f"[{i+1}/{len(samples)}] {s['image_id']}")
                validate_row_image(s)
                start=time.monotonic();out=detector.predict(s,notify=log, replay_trace=replay[str(s['image_id'])]) if replay is not None else detector.predict(s,notify=log)
                validate_row_image(s)
                row={**s,**out,'status':'ok','latency_s':round(time.monotonic()-start,3)}
                previous[s['image_id']]=row; consecutive_failures=0
            except Exception as exc:
                consecutive_failures+=1
                row={**s,'status':'error','error':str(exc)[:1000],'traceback':traceback.format_exc()}
                failures.append({'image_id':s['image_id'],'error':str(exc)})
                log(f"失败：{s['image_id']}：{type(exc).__name__}: {exc}")
                traceback.print_exc()
            with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        if progress:progress(i+1,len(samples))
        if consecutive_failures>=3:
            paused_reason="连续3张执行失败";log(paused_reason);break
        if prompt_version=='five_role_v6' and pause_on_collapse and len(previous)>=20 and len(previous)%20==0:
            from .v6_evidence import health
            h=health(list(previous.values())[-20:])
            if h['unique_scores']==1 or h['dominant_fraction']>=.95 or (h['neutral_fraction'] is not None and h['neutral_fraction']>=.95):
                paused_reason='健康监控暂停：'+str(h);log(paused_reason);break
    results=[previous[s['image_id']] for s in samples if s['image_id'] in previous]
    metrics=evaluate(results)
    metrics['full_sample']=full_metrics(read_jsonl(path),samples)
    metrics['evaluation_audit']=audit
    from .v6_evidence import health
    metrics['health']=health(results)
    metrics['coverage']=sum(r.get('prediction') in (0,1) for r in results)/max(1,len(samples))
    metrics['execution']={'skipped':skipped,'failed':len(failures),'success':len(results),'failures':failures,'paused_reason':paused_reason,'pending':len(samples)-len(results)-len(failures)}
    log(f"结束：成功 {len(results)}/{len(samples)}，失败 {len(failures)}，缓存跳过 {skipped}")
    metrics['cost']={'total_api_calls':sum(r.get('api_calls',0) for r in results),
       'prompt_tokens':sum(r.get('prompt_tokens',0) for r in results),
       'completion_tokens':sum(r.get('completion_tokens',0) for r in results),
       'total_latency_s':round(sum(r.get('latency_s',0) for r in results),2)}
    (folder/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    with (folder/'errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['image_id','label','prediction','ablation','reasoning','image_path']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in results:
            if r['label']!=r['prediction']:w.writerow({k:r.get(k) for k in fields})
    return results,metrics,folder
