"""V8 controls inside the original Multi-Agent / Ablation pages."""
from pathlib import Path
import pandas as pd
import streamlit as st
from . import v7, v8_agent_experiment as runner
from .portable_paths import short_run_id
from .agent_run_catalog import v8_saved_status

def render_runner(samples,key):
    label=lambda x:runner.LABELS[x]
    a,b=st.columns(2)
    provider=a.selectbox('模型提供方',['gpt','qwen'],key=key+'_v8_provider')
    mode=b.selectbox('输入模式',v7.INPUT_MODES,format_func=lambda x:'Image Only' if x=='image_only' else 'Image + Caption + Context（Caption-Context）',key=key+'_v8_mode')
    st.caption('V8：原始 VLM → V7 核心视觉特征 → LLM 自主规划 → 按计划执行工具 → 按需反思/追加工具 → 有界证据修正。')
    schema=st.selectbox('V7 核心视觉工具',v7.SCHEMAS,format_func=lambda x:'原始图像 flat_fill_v2（推荐）' if x==v7.NATIVE else '统一 768×768（敏感性实验）',key=key+'_v8_schema')
    if key=='ablation':
        variants=st.multiselect('批量消融配置',runner.ABLATIONS,default=list(runner.ABLATIONS),format_func=label,key=key+'_v8_variants')
        st.caption('同一批次共享原始 Baseline、V7 核心证据、规划和已执行的工具缓存；不同决策路径只使用本组实际观察到的证据。原始 Baseline 和 V7 自动作为对照。')
    else:variants=['full']
    blocked=not samples or not variants
    baseline_path=model_path=None
    if samples:
        if mode=='context_aware':
            cap=sum(not str(s.get('caption') or '').strip() for s in samples)
            ctx=sum(not str(s.get('context') or '').strip() for s in samples)
            if cap or ctx:
                st.warning(f'当前清单缺少 Caption {cap}、Context {ctx} 张。建议先在「统一实验样本集」恢复并补齐；不会自动编造正文。')
        if samples[0]['dataset']=='A':
            st.info('Dataset A：按论文/候选/图片哈希分组的五折 OOF，自动训练测试折之外的融合参数并冻结 A 模型。当前结果属于开发实验。')
            try:v7.development_splits(sorted(samples,key=lambda r:r['image_id']))
            except ValueError as e:st.error(str(e));blocked=True
        else:
            st.info('Dataset B：只调用已冻结的 A 模型进行预测，不拟合或调整阈值。')
            models=runner.compatible_models(samples,provider,schema,mode,variants)
            if models:
                name=st.selectbox('匹配的冻结 Dataset A V8 模型',list(models),key=key+'_v8_model_'+mode)
                model_path=models[name]
            else:
                st.warning('无兼容的冻结模型：请先在 Dataset A 跑对应 V8 消融配置。')
                blocked=True
        with st.expander('基础 VLM 调用与历史复用',expanded=True):
            histories=runner.matching_baselines(samples,provider,mode)
            source=st.radio('原始 Baseline 评分来源',['复用已验证历史 Baseline','重新调用视觉模型'] if histories else ['重新调用视觉模型'],key=key+'_v8_source_'+mode)
            if source.startswith('复用'):
                h=st.selectbox('历史 Baseline',list(histories),key=key+'_v8_history_'+mode)
                baseline_path=histories[h]
                st.caption('只复用原始评分，不复用旧 Agent 概念推理。Image Only 文本/路径迁移必须先证明图片哈希和完整样本身份一致。')
            st.caption('完整 V8 每图最多 4 次正常模型步骤：原始评分 1、规划 1、反思最多 2。批量消融的固定工具反思分支最多增加 1 次；失败重试另计。')
            if st.button('API 连通性测试',key=key+'_v8_api'):
                from .api_diagnostics import diagnose
                st.dataframe(pd.DataFrame(diagnose(provider,samples[0]['image_path'])),use_container_width=True)
    sid=samples[0]['sample_set_id'] if samples else 'no_set'
    model_sig=v7.load_json(model_path)['model_sha256'][:10] if model_path else 'oof'
    source_sig=v7.digest(str(baseline_path))[:8] if baseline_path else 'fresh'
    ablation_sig=v7.digest(sorted(set(variants)|{'v7'}))[:8]
    default=short_run_id(f'v8_{provider}_'+('i' if mode=='image_only' else 'c'),[sid,schema,source_sig,model_sig,ablation_sig,runner.model_settings(provider)[2]])
    name=st.text_input('实验 ID（相同配置续跑，新 ID 重新运行）',value=default,key=key+'_v8_name_'+default)
    st.caption(f'固定样本：{len(samples)} 张。V8 可按步骤恢复，全部证据齐备后才公布全样本预测。')
    if st.button('开始 / 继续运行' if key=='agent' else '批量消融 / 继续运行',key=key+'_v8_start',type='primary',disabled=blocked):
        bar=st.progress(0);status=st.empty()
        try:
            out=runner.run_many(samples,provider,variants,name,progress=lambda i,n:bar.progress(i/n,text=f'样本证据执行：{i}/{n}'),
                                notify=status.write,schema=schema,frozen_model_path=model_path,baseline_path=baseline_path,input_mode=mode)
            completed=[]
            for k,(rows,m,folder) in out.items():
                if len(rows)==len(samples):
                    completed.append(folder.name)
                    st.success(f"{label(k)}：Accuracy {m['full_sample']['accuracy']:.2%} · Coverage {m['full_sample']['coverage']:.2%}")
                else:
                    st.warning(f"{label(k)} 未输出部分预测：{m['execution']['evidence_complete']}/{len(samples)} 张证据已收齐")
            first=next(iter(out.values()))[1]
            if first['execution']['failures']:
                st.dataframe(pd.DataFrame(first['execution']['failures']),use_container_width=True)
            if completed:
                preferred=out['full'][2].name if 'full' in out else completed[-1]
                st.session_state[key+'_last_run']=preferred
                if key=='agent':st.session_state['agent_result_pending']=preferred
                if key=='ablation':st.session_state['ablation_batch_runs']=completed
                st.write('本次真实新增成功步骤及缓存：',first['execution'])
                status.write('实验完成，原始 Baseline 与所有选定对照已保存。')
        except Exception as exc:st.exception(exc)

    # Re-check persisted artifacts on every rerun, not only on the original
    # button click. This does not call the model or alter the checkpoints.
    saved=v8_saved_status(runner.OUT,name)
    if saved:
        st.markdown('**当前 V8 实验保存状态**')
        if saved['evidence_complete'] is not None:
            st.write(f"已收齐证据：{saved['evidence_complete']}/{saved['expected']} 张")
        elif not saved['saved']:
            st.info('已存在此批次目录，但尚未写入证据执行状态；可能为中断的实验。')
        if saved['saved']:
            st.success('已保存 Agent 预测文件：'+ '、'.join(saved['saved']))
            if key=='agent' and st.button('查看已保存 V8 结果',key=key+'_v8_open_'+name):
                preferred=name if name in saved['saved'] else saved['saved'][0]
                st.session_state['agent_last_run']=preferred
                st.session_state['agent_result_pending']=preferred
        if saved['missing']:
            st.warning('尚未生成可查看的预测文件：'+ '、'.join(saved['missing']))
            if saved['evidence_complete']==saved['expected'] and saved['expected']:
                st.caption('证据已收齐，但最终融合/落盘尚未全部完成。请保持原模型、输入、样本、历史来源和实验 ID，继续完成融合与保存；已校验的步骤缓存会被复用。')
            else:
                st.caption('请使用原实验 ID 和完全相同的配置续跑。未完成证据不会被当作最终预测展示。')
        if saved['missing']:
            with st.expander('查看续跑所需的原始配置'):
                st.json(saved['resume_config'])
        if saved['failures']:
            with st.expander('已记录的执行失败（无需重新调用模型即可查看）'):
                st.dataframe(pd.DataFrame(saved['failures']),hide_index=True,use_container_width=True)

def render_saved_batches(key):
    """Find original V8 stage folders independently of the active run inputs."""
    stages=runner.OUT/'v8_agent_runs'
    if not stages.is_dir():return
    history=[]
    for p in stages.iterdir():
        try:
            if p.is_dir() and (p/'run_config.json').is_file():
                history.append((p.stat().st_mtime_ns,p.name))
        except OSError:pass
    if not history:return
    names=[name for _,name in sorted(history,reverse=True)]
    with st.expander('V8 历史批次 / 离线发布结果（0 API）',expanded=True):
        st.caption('v8_agent_runs 保存步骤证据；runs 保存各方法最终预测。选择原始历史批次即可恢复缺失的结果，不依赖当前模型、输入模式或激活的清单。')
        selected=st.selectbox('选择 V8 历史批次',names,key=key+'_v8_publish_batch')
        saved=v8_saved_status(runner.OUT,selected)
        if not saved:return
        st.caption('证据目录：'+str(stages/selected))
        st.write(f"原始目标样本：{saved['expected']}；证据状态：{saved['evidence_complete'] if saved['evidence_complete'] is not None else '尚未记录'}")
        if saved['saved']:st.success('可查看的预测：'+'、'.join(saved['saved']))
        if saved['missing']:st.warning('runs 中缺少预测：'+'、'.join(saved['missing']))
        if st.checkbox('查看原始实验配置',key=key+'_v8_publish_config'):
            st.json(saved['resume_config'])
        if saved['report_exists'] and st.checkbox('查看阶段目录的已保存报告（无需发布）',key=key+'_v8_publish_preview'):
            try:
                report=v7.load_json(stages/selected/'report.json')
                rows=[{'方法':runner.LABELS.get(k,k),**{m:v.get(m) for m in ('n','accuracy','macro_f1','ai_recall','human_fpr','auroc','coverage')}} for k,v in report['metrics'].items()]
                st.dataframe(rows,hide_index=True,use_container_width=True)
                st.caption('这是阶段目录中原有的报告，不能代替完整逐图预测的配对评估。')
                st.download_button('下载阶段报告 JSON',(stages/selected/'report.json').read_bytes(),selected+'_report.json','application/json',key=key+'_v8_stage_report')
            except (OSError,ValueError,KeyError,TypeError) as exc:st.warning('无法读取历史阶段报告：'+str(exc))
        left,right=st.columns(2)
        if left.button('从缓存发布 / 恢复 runs 结果（0 API）',key=key+'_v8_publish_saved',type='primary'):
            bar=st.progress(0.);msg=st.empty()
            try:
                out=runner.publish_saved_run(selected,progress=lambda i,n:bar.progress(i/n,text=f'校验历史证据：{i}/{n}'),notify=msg.write)
                names_out=[v[2].name for v in out.values()]
                preferred=out['full'][2].name if 'full' in out else names_out[-1]
                if key=='agent':
                    st.session_state['agent_last_run']=preferred
                    st.session_state['agent_result_pending']=preferred
                else:
                    st.session_state['ablation_last_run']=preferred
                    st.session_state['ablation_batch_runs']=names_out
                st.success('已发布到 runs：'+'、'.join(names_out)+'；新增模型调用 0。')
            except Exception as exc:
                st.error('离线发布未完成（未调用模型）：'+str(exc))
        if saved['saved'] and key=='agent' and right.button('查看已有预测',key=key+'_v8_publish_open'):
            preferred=selected if selected in saved['saved'] else saved['saved'][0]
            st.session_state['agent_last_run']=preferred
            st.session_state['agent_result_pending']=preferred
        st.caption('缺失/损坏缓存、原冻结样本不可访问或历史协议不匹配时会停止，不会自动调用模型。完整旧结果不会被覆盖。')

def render_report(folder,conf):
    path=Path(folder)/'metrics.json'
    if not path.is_file():return
    m=v7.load_json(path);report=m.get('v8_report')
    if not report:return
    stage=runner.OUT/'v8_agent_runs'/conf['v8_stage_run_id'] if conf.get('v8_stage_run_id') else None
    st.subheader('V8 配对实验与 Agent 行为')
    if report['evaluation_mode']=='development_oof':
        st.warning('分组 OOF 为 Dataset A 开发实验，不属于独立泛化测试。')
    else:st.info('Dataset B 使用冻结 A 参数，未在 B 上拟合。')
    names=runner.LABELS
    metrics=pd.DataFrame([{'实验':names[k],'Accuracy':m['accuracy'],'Macro-F1':m['macro_f1'],
                            'AI Recall':m['ai_recall'],'Human FPR':m['human_fpr'],'AUROC':m['auroc'],'Coverage':m['coverage']}
                          for k,m in report['metrics'].items()]).set_index('实验')
    st.bar_chart(metrics[['Accuracy','Macro-F1','AI Recall','Human FPR']])
    st.dataframe(metrics.style.format('{:.2%}',na_rep='N/A'),use_container_width=True)
    compare=pd.DataFrame([{'实验':names[k],'Accuracy Δ vs Baseline (pp)':100*m['accuracy_delta'],
                          '纠正':m['fixed'],'新增错误':m['regressed'],'探索性 McNemar p':m['mcnemar_exact_image_level_p'],
                          '论文分组 bootstrap CI (pp)':str([round(x*100,2) for x in m['paper_cluster_bootstrap_ci95']])}
                         for k,m in report['paired_vs_baseline'].items()])
    st.dataframe(compare,use_container_width=True,hide_index=True)
    behaviors=report['agent_behavior']
    table=pd.DataFrame([{'实验':names[k],'API 尝试（单方案逻辑）':v['api_calls'],'自主规划次数':v['planning_calls'],
                         '补充工具次数':v['optional_tool_calls'],'反思调用次数':v['review_calls'],'反思覆盖率':v['review_rate']}
                        for k,v in behaviors.items()]).set_index('实验')
    st.dataframe(table,use_container_width=True)
    paths=[{'实验':names[k],'选择路径':path,'图片数':n} for k,v in behaviors.items() for path,n in v.get('tool_path_distribution',{}).items()]
    if paths:
        st.markdown('**动态工具路径分布**')
        st.dataframe(pd.DataFrame(paths),use_container_width=True,hide_index=True)
    with st.expander('消融贡献、统计检验与复用成本审计'):
        st.write('相对于 V7 的配对改善',report['paired_vs_v7'])
        st.write('Full 相对于各消融组的配对改善',report['paired_full_vs_ablation'])
        st.write('批次实际新增调用（成功步骤）',report['batch_execution'])
        st.json(report['fold_audit'])
        st.caption('不要将单次开发实验最优结果、探索性 p 值或自报置信度解释为独立测试结论。')
    for file in ('report.json','metrics.csv','paired_predictions.csv','frozen_model.json'):
        p=stage/file if stage is not None else None
        if p is not None and p.is_file():st.download_button('下载 '+file,p.read_bytes(),file,key='v8_dl_'+str(folder)+'_'+file)
