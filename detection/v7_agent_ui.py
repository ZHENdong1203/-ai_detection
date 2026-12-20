"""V7 controls embedded in original Agent / Ablation pages, not a navigation page."""
import json
from pathlib import Path
import streamlit as st
import pandas as pd
from . import v7
from .portable_paths import short_run_id
from . import v7_agent_experiment as runner

def render_runner(samples,key):
    provider=st.selectbox('模型提供方',['gpt','qwen'],key=f'{key}_v7_provider')
    input_mode=st.selectbox('输入模式',v7.INPUT_MODES,
        format_func=lambda x:{'image_only':'Image Only','context_aware':'Image + Caption + Context（Caption-Context）'}[x],
        key=f'{key}_v7_mode')
    st.caption(('仅图像' if input_mode=='image_only' else '图像 + Caption + Context')+' · 一次 VLM + OpenCV 量化特征 + Logistic Regression；固定 AI Score 阈值 0.5。')
    if samples and input_mode=='context_aware':
        missing_caption=sum(not str(r.get('caption') or '').strip() for r in samples)
        missing_context=sum(not str(r.get('context') or '').strip() for r in samples)
        if missing_caption or missing_context:st.warning(f'当前固定样本缺少 Caption：{missing_caption}/{len(samples)}；缺少 Context：{missing_context}/{len(samples)}。缺失文本保持为空，不自动补造。')
    schema=st.selectbox('视觉工具',v7.SCHEMAS,format_func=lambda x:'原始图像 flat_fill_v2（推荐，已验证）' if x==v7.NATIVE else '统一 768×768 + 边缘/频域（新增敏感性实验）',key=f'{key}_v7_schema')
    baseline_path=None;model_path=None;blocked=not samples
    if samples:
        dataset=samples[0]['dataset']
        if dataset=='A':
            st.info('Dataset A：自动按 Paper/Candidate/SHA256 分组五折 OOF。每张图仅使用未包含该来源组的训练折参数预测；完成后自动冻结 A 模型。无需另外训练。')
            try:v7.development_splits(sorted(samples,key=lambda r:r['image_id']))
            except ValueError as exc:st.error(str(exc));blocked=True
        else:
            st.info('Dataset B：仅使用已冻结的独立 A 模型；不会在 B 上拟合或调阈值。')
            models=runner.compatible_models(samples,provider,schema,input_mode)
            choices=list(models)
            if not choices:
                st.warning('尚无匹配且不重叠的 A 冻结模型。请先在统一实验样本集激活 A，运行一次 V7。')
                blocked=True
            else:
                chosen=st.selectbox('冻结的 Dataset A 模型',choices,key=f'{key}_v7_frozen_{input_mode}')
                model_path=models[chosen]
        with st.expander('调用与复用设置',expanded=False):
            source=st.radio('VLM 评分来源',['重新调用视觉模型（默认）','复用完全匹配的历史 Baseline'],key=f'{key}_v7_source')
            if source.startswith('复用'):
                histories=runner.matching_baselines(samples,provider,input_mode)
                if not histories:
                    st.error('没有同一固定样本、模型、输入模式、Prompt 和 Caption/Context 的完整 Baseline。请改为重新调用。')
                    blocked=True
                else:
                    choice=st.selectbox('历史 Baseline',list(histories),key=f'{key}_v7_baseline_{input_mode}')
                    baseline_path=histories[choice]
                    st.caption('此模式仍重新运行 OpenCV；不会重复调用 VLM。')
            else:st.caption('每张图片正常只调用一次 VLM；失败重试可能产生额外调用。')
            if st.button('API 连通性测试',key=f'{key}_v7_api'):
                from .api_diagnostics import diagnose
                st.dataframe(pd.DataFrame(diagnose(provider,samples[0]['image_path'])),use_container_width=True)
    sid=samples[0]['sample_set_id'] if samples else 'no_set'
    src='history' if baseline_path else 'fresh'
    model_sig=v7.load_json(model_path)['model_sha256'][:10] if model_path else 'oof'
    reuse_sig=v7.digest(str(baseline_path))[:8] if baseline_path else ''
    mode_tag='' if input_mode=='image_only' else '_context_aware'
    default=short_run_id(f'v7_{provider}_'+('i' if input_mode=='image_only' else 'c'),[sid,schema,src,reuse_sig,model_sig,runner.model_settings(provider)[2]])
    run_name=st.text_input('实验 ID（新 ID 重新跑，相同 ID 断点续跑）',value=default,key=f'{key}_v7_run_{default}')
    if key=='ablation':
        variants=st.multiselect('批量消融配置',runner.ABLATIONS,default=list(runner.ABLATIONS),
                     format_func=lambda x:{'full':'Full V7','score_calibration':'仅 VLM 分数校准','tool_only':'仅 OpenCV 量化特征'}[x],key='v7_ablation_variants')
        st.caption('批量消融只采集一遍 VLM 和视觉特征，三组自动复用同一份证据；另外生成原始 Baseline 对照。')
    else:variants=['full']
    st.caption(f'本次固定样本数：{len(samples)}。先收集所有证据再融合，失败样本可使用相同 ID 续跑。')
    if st.button('开始 / 继续运行' if key=='agent' else '批量运行 / 续跑',key=f'{key}_v7_start',disabled=blocked or not variants,type='primary'):
        progress=st.progress(0);status=st.empty()
        try:
            result=runner.run_many(samples,provider,variants,run_name,
                progress=lambda i,n:progress.progress(i/n,text=f'证据采集：{i}/{n}'),
                notify=status.write,schema=schema,frozen_model_path=model_path,baseline_path=baseline_path,input_mode=input_mode)
            completed=[]
            for variant,(rows,metrics,folder) in result.items():
                info=metrics['execution']
                if len(rows)==len(samples):
                    completed.append(folder.name)
                    st.success(f'{variant}：{len(rows)}/{len(samples)}，Accuracy {metrics["full_sample"]["accuracy"]:.2%}')
                    st.write('全样本评价',metrics['full_sample'])
                else:
                    st.warning(f'{variant}：特征尚未收齐（{info.get("evidence_complete",0)}/{len(samples)}），未训练或输出部分分类。相同 ID 续跑。')
                    if info.get('failures'):st.dataframe(pd.DataFrame(info['failures']),use_container_width=True)
            if completed:
                st.session_state[f'{key}_last_run']=completed[0]
                if key=='agent':st.session_state['agent_result_pending']=completed[0]
                if key=='ablation':st.session_state['ablation_batch_runs']=completed
                status.write('完成，已生成原有格式的 Agent 运行结果及同次原始 Baseline。')
        except Exception as exc:st.exception(exc)

def render_report(folder,conf):
    path=Path(folder)/'metrics.json'
    if not path.is_file():return
    m=v7.load_json(path);report=m.get('v7_report')
    if not report:return
    if report['evaluation_mode']=='development_oof':
        st.warning('V7 结果是 Dataset A 分组五折开发 OOF，不是独立 Dataset B 测试。')
    else:st.info('V7 使用冻结 A 模型预测 Dataset B，未在 B 上拟合参数。')
    names={'baseline':'原始 Baseline','score_calibration':'仅 VLM 校准','tool_only':'仅视觉工具','v7_fusion':'Full V7'}
    vals=pd.DataFrame([{'方法':names[n],'Accuracy':x['accuracy'],'Macro F1':x['macro_f1'],
                       'AI Recall':x['ai_recall'],'Human FPR':x['human_fpr'],'AUROC':x['auroc'],'Coverage':x['coverage']}
                       for n,x in report['metrics'].items()]).set_index('方法')
    st.subheader('V7 自动消融与原始 Baseline（同次证据）')
    st.caption('输入模式：'+('Image + Caption + Context' if conf.get('input_mode')=='context_aware' else 'Image Only'))
    st.bar_chart(vals[['Accuracy','Macro F1','AI Recall','Human FPR']])
    st.dataframe(vals.style.format('{:.2%}',na_rep='N/A'),use_container_width=True)
    with st.expander('分组审计、配对检验与标签来源'):
        st.write('V7 vs Baseline',report['paired_vs_baseline']['v7_fusion'])
        st.write('V7 vs 仅 VLM 校准',report['paired_v7_vs_calibration'])
        st.write('V7 vs 仅视觉工具',report['paired_v7_vs_tool_only'])
        st.write('标签来源',report['label_basis'])
        st.json(report['fold_audit'])
    stage=runner.OUT/'v7_agent_runs'/conf['v7_stage_run_id']
    for filename in ('report.json','metrics.csv','paired_predictions.csv','frozen_model.json'):
        p=stage/filename
        if p.is_file():st.download_button('下载 '+filename,p.read_bytes(),filename,key='v7_dl_'+str(folder)+filename)
