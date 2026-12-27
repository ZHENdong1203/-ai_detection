from .sampling_ui import preview_samples
from .benchmark import sample_fingerprint
"""Separate Streamlit pages for Agent inspection and ablation comparison."""
import json
from pathlib import Path
import streamlit as st
from .ui_display import arrow_safe_records
import pandas as pd
from .benchmark import OUT, read_jsonl, select_samples, load_b
from .multi_agent import ABLATIONS, VERSIONS
from .multi_agent_experiment import run
from .experiment import evaluate
from .agent_dashboard import dashboard, compare
from .agent_run_catalog import discover_runs,read_config,run_title


def _runs():
    root=OUT/'runs'
    return {p.name:p for p in sorted(root.iterdir(),reverse=True) if p.is_dir() and (p/'predictions.jsonl').exists()} if root.exists() else {}


def _rows(folder):
    latest={}
    for r in read_jsonl(folder/'predictions.jsonl'):
        if r.get('status')=='ok' and r.get('image_id'):
            latest[str(r['image_id'])]=r
    return list(latest.values())


def _image(row):
    path=Path(str(row.get('image_path') or ''))
    if path.is_file():
        st.image(str(path),width="stretch")
    else:
        st.warning(f'图片文件不可访问：{path}。请检查原始数据路径是否与当前电脑一致。')


def _details(row, prefix):
    left,right=st.columns([1,1.2])
    with left:
        _image(row)
        st.caption(f"Image ID：{row.get('image_id','')} | Generator：{row.get('generator') or 'Human original'} | Mode：{row.get('mode') or '-'}")
    with right:
        pred=row.get('prediction')
        st.metric('Agent 预测', 'AI' if pred==1 else 'Human' if pred==0 else '未知')
        if row.get('prompt_version') in ('v7_quantitative_agent','v8_adaptive_visual_agent'):
            st.write('融合 AI Score（非校准概率）：',row.get('ai_score'))
        else:st.write('置信度（模型自报）：',row.get('confidence','未提供'))
        st.write('最终 Reasoning：')
        st.write(row.get('reasoning') or '未提供')
        st.caption('真实标签仅用于离线评估，不会发送给 Agent。')
        if st.checkbox('显示真实标签（仅分析）',key=f'{prefix}_truth'):
            label=row.get('label')
            st.write('真实标签：','AI' if label==1 else 'Human' if label==0 else '未知')
        with st.expander('Caption / Context'):
            st.write('Caption：',row.get('caption') or '无')
            st.write('Context：',row.get('context') or '无')
    st.markdown('#### 各 Agent 的完整输出')
    trace=row.get('agent_trace') or {}
    if not trace:
        st.info('此实验没有保存 agent_trace，可能是普通 Baseline。')
    if 'visual_preprocess' in trace:
        with st.expander('OpenCV 视觉候选证据'):
            st.json(trace['visual_preprocess'])
            if Path(str(row.get('image_path',''))).is_file():
                from .visual_preprocess import analyze
                if trace['visual_preprocess'].get('version') == 'flat_fill_v3':
                    _,images=analyze(row['image_path'],details=True)
                    cols=st.columns(2)
                    for i,(name,img) in enumerate(images.items()):cols[i%2].image(img,caption=name)
                else:
                    st.caption('当前实验已保存的工具证据，避免用不同版本的图像分析结果替代。')
    for role in ('global_vlm','planning','tools','reflection','fusion_features','visual','structure','semantic','validator','single_structured','decision'):
        if role in trace:
            with st.expander(role,expanded=(role=='decision')):
                st.json(trace[role])
    st.caption(f"API 调用：{row.get('api_calls','-')} · Prompt tokens：{row.get('prompt_tokens','-')} · Completion tokens：{row.get('completion_tokens','-')} · 延迟：{row.get('latency_s','-')} 秒")


def _samples(key):
    from .sample_set_ui import active_samples
    return active_samples(key)

def _run_feedback(metrics):
    info=metrics.get('execution',{})
    if metrics.get("full_sample"):st.write("全样本评价",metrics["full_sample"])
    st.write(f"缓存跳过：{info.get('skipped',0)}；失败：{info.get('failed',0)}")
    if info.get('failures'):
        st.error('存在执行失败的图片，请检查下方错误。')
        st.dataframe(pd.DataFrame(info['failures']),width="stretch")
    elif info.get('skipped') == info.get('success'):
        st.info('全部使用历史成功结果，本次没有重新调用模型。请使用新实验 ID 重新运行。')


def _runner(default_ablation='full',key='agent'):
    architecture=st.radio('Agent 架构',['V8 自适应视觉智能体（默认）','V7 量化证据融合','V6 / V5 / V4 历史架构'],horizontal=True,key=f'{key}_architecture')
    if architecture.startswith('V8'):
        from .v8_agent_ui import render_runner
        render_runner(_samples(key),key)
        return
    if architecture.startswith('V7'):
        from .v7_agent_ui import render_runner
        render_runner(_samples(key),key)
        return
    _legacy_runner(default_ablation,key)

def _legacy_runner(default_ablation='full',key='agent'):
    samples=_samples(key)
    from .heldout import run_samples, conflicts, eligible, development_rows, exclusion_report, evaluation_audit
    from .evidence_profile import load_profile, build_profile
    a,b,c=st.columns(3)
    with a:provider=st.selectbox('模型提供方',['gpt','qwen'],key=f'{key}_provider')
    with b:mode=st.selectbox('输入模式',['image_only','context_aware'],key=f'{key}_mode')
    with c:ablation=st.selectbox('运行配置',ABLATIONS,index=ABLATIONS.index(default_ablation),key=f'{key}_ablation')
    from .evidence_profile import PROFILE_DIR
    profiles=sorted(p.stem for p in PROFILE_DIR.glob('*.json')) if PROFILE_DIR.exists() else []
    profile_choice=st.selectbox('人工证据指导', ['不启用']+profiles,key=f'{key}_evidence_profile')
    profile_version=None if profile_choice=='不启用' else profile_choice
    is_dev=bool(samples) and all(r.get('dataset')=='A' for r in samples)
    evaluation_mode=st.selectbox('评估模式', ['exploration','strict'] if is_dev else ['strict'],format_func=lambda x: '开发探索（允许重叠）' if x=='exploration' else '严格独立评估',key=f'{key}_evaluation_mode')
    if evaluation_mode=='exploration':st.warning('开发探索结果不可作为独立泛化证据；仅传入聚合检查指令。')
    blocked=False
    if profile_version and samples:
        try:
            overlap,papers=conflicts(load_profile(profile_version),samples)
            blocked=bool(overlap or papers) and evaluation_mode=='strict'
            if overlap or papers:
                st.warning(f'数据泄漏预检查：{len(overlap)} 张图片、{len(papers)} 篇论文重叠。严格评估需重新构建 Profile；开发探索可保留原 Profile。')
                dev=development_rows(); remaining,counts=exclusion_report(dev,samples)
                st.write({"图片重叠":counts["image_overlap"],"仅论文重叠":counts["paper_overlap"],"来源缺失":counts["missing_id"]})
                st.write(f'双人开发标注：{len(dev)} 张；过滤后：{len(remaining)} 张；排除：{len(dev)-len(remaining)} 张')
                from .annotation_evidence_stats import distribution
                if remaining:
                    dist,_=distribution(remaining)
                    st.dataframe(pd.DataFrame(dist),width="stretch")
                version=st.text_input('新 Profile 版本',value='human_evidence_v2_heldout',key=f'{key}_new_profile')
                if st.button('生成无泄漏 Profile',key=f'{key}_generate',disabled=not remaining):
                    obj,target=build_profile([str(r['image_id']) for r in remaining],version)
                    if any(conflicts(obj,samples)):raise ValueError('生成后隔离验证失败')
                    st.success(f'已冻结 {version}，请在人工证据指导下拉框选择新版本（必要时刷新页面）。')
            else:st.success('数据泄漏预检查通过：图片与论文均无重叠。')
            if evaluation_mode=='exploration':st.info('可保留原 Profile 继续开发实验。')
            evaluation_audit(load_profile(profile_version),samples,evaluation_mode)
        except Exception as exc:blocked=True;st.error(str(exc))
    prompt_version=st.selectbox("Prompt 版本",VERSIONS,key=f"{key}_prompt_version")
    threshold=st.number_input("固定 AI Score 阈值（V5/V6；开发集确定后冻结）",min_value=0.0,max_value=1.0,value=0.5,step=0.01,key=f"{key}_threshold") if prompt_version!='five_role_v4' else .5
    replay=None
    if prompt_version=='five_role_v6' and key=='agent':
        replay_name=st.selectbox('重放 V5（仅 Validator + Decision）',['不重放']+[n for n,p in _runs().items() if any(r.get('prompt_version')=='five_role_v5' for r in _rows(p)[:1])])
        if replay_name!='不重放':
            old=_rows(_runs()[replay_name]);conf=json.loads((_runs()[replay_name]/'config.json').read_text(encoding='utf-8'))
            if any(conf.get(k)!=v for k,v in [('provider',provider),('input_mode',mode),('ablation',ablation),('evidence_profile_version',profile_version)]) or ablation!='full':
                st.error('重放要求与原实验相同模型提供方、输入、Profile，且为 full');blocked=True
            if not samples or conf.get('sample_set_id')!=samples[0]['sample_set_id'] or {str(r['image_id']):r.get('image_sha256') for r in old}!={str(r['image_id']):r['image_sha256'] for r in samples}:
                st.error('重放必须使用同一冻结样本集，且历史轨迹完整');blocked=True
            else:
                replay={str(r['image_id']):r['agent_trace'] for r in old}
                st.caption(f'重放 {len(samples)} 张固定样本，每张预计两次调用。')
        st.caption('试运行请在统一实验样本集页面新建较小清单；禁止二次抽样。')
    if st.button("API 连通性测试（纯文本 / 单图 / 多图）",key=f"{key}_api_test",disabled=not samples):
        from .api_diagnostics import diagnose
        st.dataframe(pd.DataFrame(diagnose(provider,samples[0]["image_path"])),width="stretch")
    frozen_id=samples[0]['sample_set_id'] if samples else 'no_set'
    run_name=st.text_input('实验 ID（相同配置可断点续跑）',value=f'{key}_repair1_{prompt_version}_{threshold}_{provider}_{mode}_{ablation}_{profile_version or chr(48)}_{evaluation_mode}_{frozen_id}',key=f'{key}_run_id_{prompt_version}_{threshold}_{provider}_{mode}_{ablation}_{profile_version}_{evaluation_mode}_{frozen_id}')
    if key=='ablation':
        variants=st.multiselect('批量消融配置',ABLATIONS,default=list(ABLATIONS))
        workers=st.slider('并行实验数（单批次 API 并发上限）',1,4,3,key='ablation_workers')
        st.caption('每组独立保存；并发数过高可能触发模型限流。')
        if st.button('批量运行 / 续跑',disabled=not samples or not variants or blocked):
            from .ablation_parallel import events
            overall=st.progress(0,text='总体进度')
            bars={v:st.progress(0,text=f'{v}：等待') for v in variants}
            statuses={v:st.empty() for v in variants}
            counts={v:0 for v in variants}
            completed=[]
            for event,v,data in events(samples,provider,mode,variants,run_name,profile_version,workers,evaluation_mode,prompt_version,threshold):
                if event=='start':statuses[v].write(f'{v}：运行中')
                elif event=='log':statuses[v].caption(data)
                elif event=='progress':
                    i,n=data;counts[v]=i
                    bars[v].progress(i/n,text=f'{v}：{i}/{n}')
                elif event=='done':
                    n,metrics,folder=data
                    statuses[v].write(f'{v}：成功 {n}/{len(samples)}')
                    _run_feedback(metrics)
                    completed.append(Path(folder).name)
                elif event=='error':statuses[v].error(f'{v}：{data}')
                overall.progress(sum(counts.values())/(len(samples)*len(variants)),text=f'已处理 {sum(counts.values())}/{len(samples)*len(variants)} 张次')
            st.session_state['ablation_batch_runs']=completed
            st.info('批次已结束；失败样本可使用相同实验 ID 续跑。')
    st.caption(f'本次选中 {len(samples)} 张。运行期间会逐张保存结果。')
    if st.button('开始 / 继续运行',key=f'{key}_start',disabled=not samples or blocked,type='primary'):
        progress=st.progress(0)
        status=st.empty()
        try:
            rows,metrics,folder=run(samples,provider,mode,ablation,run_name,lambda i,n:progress.progress(i/n),evidence_profile_version=profile_version,notify=status.write,evaluation_mode=evaluation_mode,prompt_version=prompt_version,threshold=threshold,replay=replay)
            _run_feedback(metrics)
            st.session_state[f'{key}_last_run']=folder.name
            if key=='agent':st.session_state['agent_result_pending']=folder.name
            (st.success if len(rows)==len(samples) else st.warning)(f'成功 {len(rows)}/{len(samples)} 张，保存目录：{folder}')
        except Exception as e:st.exception(e)


def render_agent():
    st.header('⑥ Multi-Agent 检测')
    st.caption('V8 默认：动态规划、按需工具调用与反思、有界证据融合；保留 V7 和历史五角色实验。')
    with st.expander('运行新的 Agent 实验',expanded=True):_runner('full','agent')
    from .v8_agent_ui import render_saved_batches
    render_saved_batches('agent')
    catalog=discover_runs(OUT/'runs')
    runs={name:entry['folder'] for name,entry in catalog.items()}
    agent_runs={name:entry['folder'] for name,entry in catalog.items() if entry['version']}
    if not agent_runs:
        st.info('尚未找到已保存的 Agent 预测文件。若 V8 只完成证据采集，请检查上方实验保存状态。')
        return
    st.subheader('已保存的 Agent 实验结果')
    counts={v:sum(catalog[n]['version']==v for n in agent_runs) for v in ('V8','V7','历史架构')}
    st.caption('各架构已保存实验数：'+' · '.join(f'{v} {count}' for v,count in counts.items()))
    versions=['全部版本']+[v for v in ('V8','V7','历史架构') if any(catalog[n]['version']==v for n in agent_runs)]
    last=st.session_state.get('agent_last_run')
    # A successful run should always become selectable, even if an old
    # architecture filter or previously selected widget had been retained.
    pending=st.session_state.pop('agent_result_pending',None)
    if pending in agent_runs:
        st.session_state['agent_result_version']='全部版本'
        last=pending
    if st.session_state.get('agent_result_version') not in versions:
        st.session_state['agent_result_version']='全部版本'
    version=st.selectbox('架构版本',versions,key='agent_result_version')
    names=[name for name in agent_runs if version=='全部版本' or catalog[name]['version']==version]
    preferred=last if last in names else names[0]
    selector='agent_inspect_result_'+version
    if pending in names or st.session_state.get(selector) not in names:
        st.session_state[selector]=preferred
    chosen=st.selectbox('选择 Agent 实验',names,format_func=lambda n:run_title(n,catalog[n]),key=selector)
    st.caption(f"已找到 {len(names)} 个实验（按预测保存时间倒序）。当前结果目录：{agent_runs[chosen]}")
    agent_conf=catalog[chosen]['config']
    try:rows=_rows(agent_runs[chosen])
    except (OSError,ValueError,TypeError) as exc:
        st.error('预测文件读取失败：'+str(exc));return
    if not rows:
        st.warning('此实验已存在预测文件，但暂无成功预测；请查看失败记录，不会将其视为已完成。')
        try:
            raw=read_jsonl(agent_runs[chosen]/'predictions.jsonl')
            if raw:st.dataframe(arrow_safe_records(raw),width="stretch")
        except (OSError,ValueError,TypeError):pass
        return
    st.write(f'执行成功（含拒判）：{len(rows)} 张')
    if agent_conf.get('sample_set_id'):
        from .paired_evaluation import full_metrics
        from .sample_manager import samples_for
        try:st.write('全样本评价',full_metrics(read_jsonl(agent_runs[chosen]/'predictions.jsonl'),samples_for(agent_conf['sample_set_id'])))
        except (OSError,ValueError) as exc:st.warning(str(exc))
    from .v6_evidence import health
    st.write('运行健康与拒判统计',health([{**r,'agent_trace':r.get('agent_trace') if isinstance(r.get('agent_trace'),dict) else {}} for r in rows]))
    dashboard(rows)
    if catalog[chosen]['version']=='V8':
        from .v8_agent_ui import render_report
        render_report(agent_runs[chosen],agent_conf)
    elif catalog[chosen]['version']=='V7':
        from .v7_agent_ui import render_report
        render_report(agent_runs[chosen],agent_conf)
    else:
        with st.expander('离线证据融合（开发集论文分组五折，旧版诊断）'):
            kind=st.selectbox('分类器',['Logistic Regression','Random Forest','XGBoost'])
            if st.button('运行离线交叉验证'):
                try:
                    from .v6_analysis import grouped_oof
                    st.json(grouped_oof(rows,kind))
                except Exception as exc:st.error(str(exc))
        from .score_analysis import render
        render(rows)
    baseline_runs=[]
    for n,p in runs.items():
        if n in agent_runs:continue
        try:
            if _rows(p):baseline_runs.append(n)
        except (OSError,ValueError,TypeError):continue
    if baseline_runs:
        baseline_options=['不比较']+baseline_runs
        preferred=agent_conf.get('v8_baseline_run') or agent_conf.get('v7_baseline_run')
        baseline=st.selectbox('Baseline 对照',baseline_options,index=baseline_options.index(preferred) if preferred in baseline_options else 0,key='agent_baseline_'+chosen)
        if baseline!='不比较':
            other=_rows(runs[baseline])
            if {(r.get('model'),r.get('input_mode')) for r in rows} != {(r.get('model'),r.get('input_mode')) for r in other}:
                st.warning('模型或输入模式不同，不能归因于 Agent 架构。')
            compare(read_jsonl(agent_runs[chosen]/'predictions.jsonl'),read_jsonl(runs[baseline]/'predictions.jsonl'),configs={'Agent':agent_conf,'Baseline':read_config(runs[baseline])})
    search=st.text_input('筛选 Image ID',key='agent_image_search')
    filtered=[r for r in rows if search.lower() in str(r['image_id']).lower()]
    if not filtered:st.warning('没有匹配图片');return
    ids=[str(r['image_id']) for r in filtered]
    selected=st.selectbox('选择图片',ids,key=f'agent_inspect_image_{chosen}')
    row=next(r for r in filtered if str(r['image_id'])==selected)
    _details(row,f'agent_{chosen}_{selected}')


def render_ablation():
    st.header('⑦ Multi-Agent 消融实验')
    st.caption('分别运行完整模型和移除模块的配置，并在相同图片集合上比较。')
    with st.expander('运行消融配置',expanded=False):_runner('no_validator','ablation')
    from .v8_agent_ui import render_saved_batches
    render_saved_batches('ablation')
    catalog=discover_runs(OUT/'runs')
    config_runs={name:(entry['folder'],entry['config']) for name,entry in catalog.items()
                 if entry['version'] and entry['config'].get('method')=='multi_agent'}
    if not config_runs:st.info('尚未找到 Multi-Agent 消融实验。');return
    chosen=st.multiselect('选择需要比较的实验',list(config_runs),default=[n for n in st.session_state.get('ablation_batch_runs',[]) if n in config_runs] or list(config_runs)[:min(8,len(config_runs))],key='ablation_compare_runs_'+str(st.session_state.get('ablation_batch_runs',[])))
    if not chosen:return
    v8_choices=[n for n in chosen if catalog[n]['version']=='V8']
    if v8_choices:
        from .v8_agent_ui import render_report
        ref=st.selectbox('查看 V8 同批次报告（包含 Baseline）',v8_choices,key='ablation_v8_report')
        with st.expander('V8 同批次完整报告',expanded=True):render_report(*config_runs[ref])
    from .paired_evaluation import audit
    from .pairing_ui import render_audit
    pairing=audit({name:read_jsonl(config_runs[name][0]/'predictions.jsonl') for name in chosen},{name:config_runs[name][1] for name in chosen})
    render_audit(pairing,'ablation_audit')
    datasets=pairing['indices']; common=set(pairing['common'])
    st.write(f'所有选中实验共同有效预测：**{len(common)} 张**')
    if not common:st.warning('没有共同的 Image ID，无法公平比较。请使用相同样本和抽样种子运行各组。');return
    summary=[]
    for name in chosen:
        rows=[datasets[name][image_id] for image_id in sorted(common)]
        m=evaluate(rows)['overall']
        conf=config_runs[name][1]
        summary.append({'实验':name,'配置':conf.get('ablation','-'),'Prompt':conf.get('prompt_version','legacy'),'模型':conf.get('provider','-'),'输入':conf.get('input_mode','-'),'Profile':conf.get('evidence_profile_version') or '无','评估模式':conf.get('evaluation_audit',{}).get('mode','legacy'),'重叠图片':conf.get('evaluation_audit',{}).get('overlap_images'),'重叠论文':conf.get('evaluation_audit',{}).get('overlap_papers'),'样本数':len(rows),
                        'Accuracy':m.get('accuracy'),'AI Recall':m.get('recall_ai'),'Human FPR':m.get('human_fpr'),'Macro-F1':m.get('macro_f1'),
                        'Balanced Accuracy':m.get('balanced_accuracy'),'API 调用':sum(r.get('api_calls',0) for r in rows),
                        'Tokens':sum((r.get('prompt_tokens') or 0)+(r.get('completion_tokens') or 0) for r in rows),
                        '自主规划':sum(r.get('planning_calls',0) for r in rows),'反思调用':sum(r.get('review_calls',0) for r in rows),'补充工具':sum(r.get('optional_tool_calls',0) for r in rows)})
    if any(r["评估模式"] in ("exploration","legacy","development_oof") for r in summary):st.warning("包含开发探索或旧版未审计实验，不可作为独立泛化证据。")
    df=pd.DataFrame(summary)
    from .ablation_dashboard import render_comparison
    render_comparison(df,datasets,common,config_runs,chosen)
    st.download_button('下载消融对比 CSV',df.to_csv(index=False).encode('utf-8-sig'),'ablation_comparison.csv','text/csv')
    if len({(r['模型'],r['输入']) for r in summary})>1:
        st.warning('所选实验模型或输入模式不同，不能直接将差异归因于消融模块。')
    st.markdown('#### 逐图对比')
    image_id=st.selectbox('选择共同图片',sorted(common),key='ablation_compare_image')
    first=datasets[chosen[0]][image_id]
    left,right=st.columns([1,1.3])
    with left:_image(first)
    with right:
        for name in chosen:
            r=datasets[name][image_id]
            st.write(f"**{name}**：{'AI' if r['prediction']==1 else 'Human'} · {r.get('confidence','-')}")
            with st.expander(f'{name} · Reasoning 与 Agent 轨迹'):
                st.write(r.get('reasoning') or '无')
                st.json(r.get('agent_trace') or {})
    st.caption('消融分析应比较同一组图片、同一基础模型及输入模式；统计差异不能单独证明因果贡献。')
