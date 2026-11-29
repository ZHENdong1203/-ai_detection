"""Separate Streamlit pages for Agent inspection and ablation comparison."""
import json
from pathlib import Path
import streamlit as st
import pandas as pd
from .benchmark import OUT, read_jsonl, select_samples, load_b
from .multi_agent import ABLATIONS
from .multi_agent_experiment import run
from .experiment import evaluate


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
        st.image(str(path),use_container_width=True)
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
        st.write('置信度（模型自报）：',row.get('confidence','未提供'))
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
    for role in ('visual','structure','semantic','validator','single_structured','decision'):
        if role in trace:
            with st.expander(role,expanded=(role=='decision')):
                st.json(trace[role])
    st.caption(f"API 调用：{row.get('api_calls','-')} · Prompt tokens：{row.get('prompt_tokens','-')} · Completion tokens：{row.get('completion_tokens','-')} · 延迟：{row.get('latency_s','-')} 秒")


def _samples():
    source=st.selectbox('数据来源',['Dataset A（开发）','Dataset B（独立测试）'],key='agent_page_source')
    if source.startswith('Dataset A'):
        path=OUT/'dataset_a_split.jsonl'
        if not path.exists():
            st.warning('请先在 Benchmark 页面构建 Dataset A。')
            return []
        balanced=st.checkbox('每原图配一张 AI',value=True,key='agent_page_balanced')
        seed=st.number_input('抽样种子',0,100000,42,key='agent_page_seed')
        n=st.number_input('最多论文数（0 为全部）',0,100000,3,key='agent_page_n')
        return select_samples(read_jsonl(path),'dev',balanced,int(seed),int(n))
    st.warning('Dataset B 应仅在配置冻结后运行，不要依据测试结果反复调整方法。')
    try:return load_b()
    except Exception as e:st.error(f'Dataset B 不可用：{e}');return []


def _runner(default_ablation='full',key='agent'):
    samples=_samples()
    a,b,c=st.columns(3)
    with a:provider=st.selectbox('模型提供方',['gpt','qwen'],key=f'{key}_provider')
    with b:mode=st.selectbox('输入模式',['image_only','context_aware'],key=f'{key}_mode')
    with c:ablation=st.selectbox('运行配置',ABLATIONS,index=ABLATIONS.index(default_ablation),key=f'{key}_ablation')
    from .evidence_profile import PROFILE_DIR
    profiles=sorted(p.stem for p in PROFILE_DIR.glob('*.json')) if PROFILE_DIR.exists() else []
    profile_choice=st.selectbox('人工证据指导', ['不启用']+profiles,key=f'{key}_evidence_profile')
    profile_version=None if profile_choice=='不启用' else profile_choice
    run_name=st.text_input('实验 ID（相同配置可断点续跑）',value=f'{key}_{provider}_{mode}_{ablation}',key=f'{key}_run_id')
    st.caption(f'本次选中 {len(samples)} 张。运行期间会逐张保存结果。')
    if st.button('开始 / 继续运行',key=f'{key}_start',disabled=not samples,type='primary'):
        progress=st.progress(0)
        try:
            rows,metrics,folder=run(samples,provider,mode,ablation,run_name,lambda i,n:progress.progress(i/n),evidence_profile_version=profile_version)
            st.session_state[f'{key}_last_run']=folder.name
            st.success(f'完成 {len(rows)}/{len(samples)} 张，保存目录：{folder}')
        except Exception as e:st.error(f'运行失败：{e}')


def render_agent():
    st.header('⑥ Multi-Agent 检测')
    st.caption('单独查看图片、最终 Human/AI 预测、Reasoning 和五角色输出。')
    with st.expander('运行新的 Agent 实验',expanded=False):_runner('full','agent')
    runs=_runs()
    agent_runs={k:v for k,v in runs.items() if any('agent_trace' in r for r in _rows(v)[:3])}
    if not agent_runs:
        st.info('尚未找到包含 Agent 输出的成功实验。请先运行上方实验。')
        return
    names=list(agent_runs)
    last=st.session_state.get('agent_last_run')
    chosen=st.selectbox('选择 Agent 实验',names,index=names.index(last) if last in names else 0,key='agent_inspect_run')
    rows=_rows(agent_runs[chosen])
    if not rows:st.info('当前实验暂无成功预测。');return
    st.write(f'成功预测：{len(rows)} 张')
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
    runs=_runs()
    config_runs={}
    for name,path in runs.items():
        cp=path/'config.json'
        if cp.exists():
            try:
                conf=json.loads(cp.read_text(encoding='utf-8'))
                if conf.get('method')=='multi_agent':config_runs[name]=(path,conf)
            except (ValueError,OSError):pass
    if not config_runs:st.info('尚未找到 Multi-Agent 消融实验。');return
    chosen=st.multiselect('选择需要比较的实验',list(config_runs),default=list(config_runs)[:min(6,len(config_runs))],key='ablation_compare_runs')
    if not chosen:return
    datasets={name:{str(r['image_id']):r for r in _rows(config_runs[name][0])} for name in chosen}
    common=set.intersection(*(set(v) for v in datasets.values())) if datasets else set()
    st.write(f'所有选中实验共同完成的图片：**{len(common)} 张**')
    if not common:st.warning('没有共同的 Image ID，无法公平比较。请使用相同样本和抽样种子运行各组。');return
    summary=[]
    for name in chosen:
        rows=[datasets[name][image_id] for image_id in sorted(common)]
        m=evaluate(rows)['overall']
        conf=config_runs[name][1]
        summary.append({'实验':name,'配置':conf.get('ablation','-'),'模型':conf.get('provider','-'),'输入':conf.get('input_mode','-'),'Profile':conf.get('evidence_profile_version') or '无','样本数':len(rows),
                        'AI Recall':m.get('recall_ai'),'Human FPR':m.get('human_fpr'),'Macro-F1':m.get('macro_f1'),
                        'Balanced Accuracy':m.get('balanced_accuracy'),'API 调用':sum(r.get('api_calls',0) for r in rows),
                        'Tokens':sum((r.get('prompt_tokens') or 0)+(r.get('completion_tokens') or 0) for r in rows)})
    df=pd.DataFrame(summary)
    st.dataframe(df,use_container_width=True,hide_index=True)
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
