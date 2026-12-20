"""Unified execution and paired Leaderboard for partner baselines and Agents."""
import pandas as pd
import streamlit as st
from . import enhanced_baseline as eb, v7
from .baseline import model_settings
from .benchmark import OUT
from .sample_set_ui import active_samples
from .portable_paths import short_run_id
from .paired_evaluation import mcnemar
from .baseline_result_ui import render_result_detail, render_trace

def _csv(df):
    return df.to_csv(index=False).encode('utf-8-sig')

def saved_runs():
    """Read result metadata only, without modifying history or invoking models."""
    result={}
    for path in sorted((OUT/'runs').glob('*/config.json')):
        try:
            config=v7.load_json(path)
            if isinstance(config,dict) and (path.parent/'predictions.jsonl').is_file():
                result[path.parent.name]=(path.parent,config)
        except (OSError,ValueError,TypeError):continue
    return result

def _matches(config,samples,mode):
    return bool(samples) and config.get('sample_set_id')==samples[0]['sample_set_id'] and config.get('input_mode')==mode and set(config.get('image_ids') or [])=={r['image_id'] for r in samples}

def _is_enhancement(config):
    return config.get('method')=='enhanced_baseline' or (
        config.get('method')=='baseline' and bool(config.get('enhanced_stage_run_id')))

def _run_title(name,config):
    variant=config.get('baseline_variant')
    if variant:
        title=eb.TITLES.get(variant,variant)
    elif config.get('method')=='baseline':
        title=eb.TITLES.get('direct_'+str(config.get('provider','')), 'Direct Baseline')
    else:
        title=config.get('ablation') or config.get('method') or '未知方法'
    mode='Image-only' if config.get('input_mode')=='image_only' else 'Caption-Context' if config.get('input_mode')=='context_aware' else '未知输入'
    return f'{title} · {config.get("provider") or "未知模型"} · {mode} · {name}'

def render_saved_results(catalog,samples=None,mode=None):
    """Independent single-run browser, identical detail component to Baseline.

    The full history can be browsed after restarting Streamlit, even when no
    sample set is active. Paired comparisons remain subject to strict matching.
    """
    st.subheader('已保存的增强 Baseline 实验结果')
    histories={name:(folder,c) for name,(folder,c) in catalog.items() if _is_enhancement(c)}
    if not histories:
        st.info('暂无保存的增强 Baseline 结果。批量运行后可在此选择具体方法查看，无需再次调用模型。')
        return
    sid=samples[0]['sample_set_id'] if samples else 'history'
    show_all=not samples or st.checkbox('显示其他样本集 / 输入模式的历史增强 Baseline',value=False,key='eb_show_history_'+sid+'_'+str(mode))
    visible={name:(folder,c) for name,(folder,c) in histories.items() if show_all or _matches(c,samples,mode)}
    if not visible:
        st.info('当前冻结样本集与输入模式暂无保存的结果；可勾选上方选项查看其他历史实验。')
        return
    choices=sorted(visible, key=lambda name: (
        visible[name][1].get('method')!='enhanced_baseline',
        -visible[name][0].joinpath('config.json').stat().st_mtime,
        name))
    preferred=next((x for x in st.session_state.get('eb_last',[]) if x in visible and visible[x][1].get('method')=='enhanced_baseline'),choices[0])
    selector_key='eb_result_selected_'+sid+'_'+str(mode)
    if st.session_state.get(selector_key) not in choices:
        st.session_state[selector_key]=preferred
    name=st.selectbox('查看实验',choices,format_func=lambda x:_run_title(x,visible[x][1]),key=selector_key)
    folder,config=visible[name]
    st.caption(f'冻结样本集：{config.get("sample_set_id") or "未知"}')
    detail=render_result_detail(folder,key='enhanced_detail_'+name)
    if detail:
        render_trace(detail,key='enhanced_trace_'+name)
    return config

def render():
    st.header('增强 Baseline 与 Agent 对比')
    st.caption('统一冻结样本、统一输入模式；直接推理、双模型集成、多次投票、分阶段推理与 V7/V8 在同一口径下比较。')
    samples=active_samples('enhanced_baseline')
    if not samples:
        render_saved_results(saved_runs())
        return
    sid=samples[0]['sample_set_id']
    if samples[0]['dataset']=='A':
        st.info('Dataset A 为开发集；结果用于方法开发和诊断，独立测试结论需要冻结方法后在 Dataset B 验证。')
    a,b=st.columns(2)
    provider=a.selectbox('SC / Multi-Step 使用的 VLM',['gpt','qwen'],key='eb_provider')
    mode=b.selectbox('输入模式',v7.INPUT_MODES,format_func=lambda x:'Image-only' if x=='image_only' else 'Image + Caption + Context',key='eb_mode')
    if mode=='context_aware' and any(not r.get('caption') or not r.get('context') for r in samples):
        st.warning('当前清单有文本缺失，请先使用「统一实验样本集」补齐 Caption / Context，以获得完整的图文对比。')
    st.subheader('批量运行增强 Baseline')
    methods=st.multiselect('实验方法',eb.METHODS,default=list(eb.METHODS),format_func=lambda x:eb.TITLES[x],key='eb_methods')
    st.caption('SC-1/3/5 共用 5 次独立调用；Ensemble 四种规则共用两个 Direct 结果。Multi-Step 为证据提取、复核、最终判断三次调用；Structured 为单次调用。')
    members=['gpt','qwen'] if set(methods)&set(eb.ENSEMBLE) else [provider]
    history={}
    for p in members:
        st.caption(p.upper()+' 模型：'+model_settings(p)[2])
        sources=eb.matching_directs(samples,p,mode)
        options=list(sources)+['__fresh__']
        chosen=st.selectbox(p.upper()+' Direct 基础预测',options,format_func=lambda x:'重新运行 Direct（不复用历史）' if x=='__fresh__' else '复用 '+x,key='eb_source_'+p+'_'+sid+'_'+mode)
        if chosen in sources:history[p]=sources[chosen]
    expected=eb.planned_steps(methods,provider,history)*len(samples) if methods else 0
    st.info(f'已冻结 {len(samples)} 张；从零开始运行所选增强方法，预计新增最多 {expected} 个模型步骤（不含失败后人工确认的重试）。继续同 ID 会自动跳过已完成的步骤。')
    signature=[sid,mode,provider,sorted(methods),{p:str(v) for p,v in history.items()},[model_settings(p)[2] for p in members],eb.VERSION]
    default=short_run_id('eb_'+provider+'_'+('i' if mode=='image_only' else 'c'),signature)
    run_id=st.text_input('批次 ID（相同配置续跑）',value=default,key='eb_id_'+default)
    limit=int(st.number_input('本次最多新增模型步骤（0 表示不限制）',min_value=0,value=0,key='eb_limit'))
    ack=st.checkbox('我已核对供应商账单，允许继续计费状态不明的历史请求',value=False,key='eb_ack')
    if st.button('开始 / 继续批量 Baseline',type='primary',disabled=not methods,key='eb_start'):
        bar=st.progress(0.);status=st.empty()
        def tick(n,total):
            bar.progress(n/total);status.caption(f'样本处理进度：{n}/{total}')
        try:
            out,report=eb.run_many(samples,provider,mode,methods,run_id,history=history,progress=tick,notify=lambda x:status.caption(x),max_new_steps=limit or None,ack_unknown=ack)
            st.session_state['eb_last']=[v[2].name for v in out.values()]
            selected_variant=next((out[k][2].name for k in eb.METHODS if k in out),None)
            if selected_variant:
                st.session_state['eb_result_selected_'+sid+'_'+mode]=selected_variant
            if report['stopped_reason']:st.warning(report['stopped_reason'])
            elif all(m['full_sample']['valid']==len(samples) for _,m,_ in out.values()):st.success('全部所选方法已完成固定样本集。')
            else:st.warning('存在失败或未完成样本；相同 ID 可续跑。')
            st.write('本次新增步骤尝试：',report['new_model_steps_this_invocation'],'缓存命中：',report['cache_hits'])
        except Exception as exc:st.error(str(exc))
    report_path=None
    try:
        eb._safe_name(run_id)
        report_path=OUT/'enhanced_baseline_runs'/run_id/'report.json'
    except ValueError as exc:st.error(str(exc))
    catalog=saved_runs()
    st.divider()
    detail_config=render_saved_results(catalog,samples,mode)
    batch_id=run_id
    report_sid,report_mode=sid,mode
    if detail_config and detail_config.get('enhanced_stage_run_id'):
        batch_id=detail_config['enhanced_stage_run_id']
        report_sid,report_mode=detail_config.get('sample_set_id'),detail_config.get('input_mode')
        try:
            eb._safe_name(batch_id)
            report_path=OUT/'enhanced_baseline_runs'/batch_id/'report.json'
        except (TypeError,ValueError):
            report_path=None
    if report_path is not None and report_path.is_file():
        report=v7.load_json(report_path)
        if report.get('sample_set_id')==report_sid and report.get('input_mode')==report_mode:
            df=pd.DataFrame([{'方法':eb.TITLES.get(k,k),**m['full_sample'],'AUROC（有效）':m['overall']['auroc'],**m['cost'],**m.get('self_consistency',{})} for k,m in report['methods'].items()]).drop(columns=['states'],errors='ignore')
            with st.expander('批次运行汇总与 API 开销 · '+batch_id,expanded=False):
                st.dataframe(df,hide_index=True,use_container_width=True)
                st.write('本批次累计去重模型成本（含已知失败开销；不含历史 Direct 费用）',report.get('cumulative_unique_cost',{}))
                st.caption('API calls / Tokens 是每种方法的逻辑开销；共享步骤不代表本批次实际重复付费。未完成的分母仍为全部固定样本。')
                st.download_button('下载批次指标 CSV',_csv(df),batch_id+'_metrics.csv','text/csv',key='eb_metrics')
                st.download_button('下载批次报告 JSON',report_path.read_bytes(),batch_id+'_report.json','application/json',key='eb_report')
    st.divider()
    st.subheader('同样本 Benchmark 排行与配对检验')
    folders={name:folder for name,(folder,c) in catalog.items() if _matches(c,samples,mode)}
    if not folders:
        st.info('暂无与当前冻结样本集、输入模式完全匹配的结果。请运行 Direct、增强 Baseline、V7 或 V8。');return
    selection=st.multiselect('选择需要对比的有效实验（含 V7/V8 与消融）',list(folders),default=[x for x in st.session_state.get('eb_last',[]) if x in folders],format_func=lambda x:_run_title(x,catalog[x][1]),key='eb_compare_'+sid+'_'+mode)
    if not selection:return
    try:table,audit,configs=eb.compare_frozen(samples,{k:folders[k] for k in selection},mode)
    except Exception as exc:st.error('配对对比失败：'+str(exc));return
    df=pd.DataFrame(table).drop(columns=['states'],errors='ignore')
    st.dataframe(df,hide_index=True,use_container_width=True)
    st.caption(f'全样本分母：{len(samples)}；所有选中方法共同有效：{len(audit["common"])}。覆盖率不足时，不能以仅有效样本的高准确率作为改善结论。')
    st.bar_chart(df.set_index('run')[['accuracy','macro_f1','coverage']])
    st.caption('AI Recall 越高越好；Human FPR 越低越好（注意同时查看覆盖率）。')
    st.bar_chart(df.set_index('run')[['ai_recall','human_fpr']])
    st.download_button('下载全方法对比 CSV',_csv(df),'enhanced_baseline_comparison.csv','text/csv')
    st.download_button('下载逐图配对审计 CSV',_csv(pd.DataFrame(audit['details'])),'enhanced_baseline_paired.csv','text/csv')
    if len(selection)>1:
        ref=st.selectbox('配对检验参照方法',selection,key='eb_ref')
        paired=[]
        for other in selection:
            if other==ref:continue
            common=[i for i in audit['common']]
            x,y=audit['indices'][ref],audit['indices'][other]
            fixed=sum(x[i]['prediction']!=x[i]['label'] and y[i]['prediction']==y[i]['label'] for i in common)
            regressed=sum(x[i]['prediction']==x[i]['label'] and y[i]['prediction']!=y[i]['label'] for i in common)
            paired.append({'方法':other,'共同有效':len(common),'修正错误':fixed,'新增错误':regressed,'Accuracy Δ（共同有效）':(fixed-regressed)/len(common) if common else None,'McNemar p（未校正）':mcnemar(fixed,regressed) if common else None})
        st.dataframe(paired,hide_index=True,use_container_width=True)
        st.caption('检验使用所有所选实验的共同有效样本；多重比较的 p 值未校正。开发集上的差异不等于独立泛化收益。')
    with st.expander('逐图查看预测、投票与推理轨迹'):
        chosen_run=st.selectbox('查看实验',selection,key='eb_trace_run')
        rows=audit['indices'][chosen_run]
        ids=sorted(rows)
        if ids:
            iid=st.selectbox('图片 ID',ids,key='eb_trace_image')
            row=rows[iid]
            st.json({k:row.get(k) for k in ('label','prediction','status','ai_score','confidence','reasoning','baseline_trace','agent_trace','error') if k in row})
