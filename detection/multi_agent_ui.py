"""Agent and ablation experiment interface. Existing annotation UI is untouched."""
import streamlit as st
from .benchmark import OUT,read_jsonl,select_samples,load_b
from .multi_agent import ABLATIONS
from .multi_agent_experiment import run
from .annotation_agent_analysis import export

def render():
    st.subheader('⑥ Multi-Agent 与消融实验')
    st.caption('人工标注与真实标签不会传入模型；仅在推理完成后做离线分析。')
    source=st.radio('数据来源',['dataset_a_dev','dataset_b_final'],horizontal=True,key='ma_source')
    if source=='dataset_a_dev':
        path=OUT/'dataset_a_split.jsonl'
        if not path.exists():st.info('请先构建 Dataset A');return
        samples=read_jsonl(path)
        balanced=st.checkbox('每原图配一个 AI',value=True,key='ma_balanced')
        seed=st.number_input('抽样种子',0,100000,42,key='ma_seed')
        papers=st.number_input('最多论文数（0=全部）',0,100000,3,key='ma_papers')
        samples=select_samples(samples,'dev',balanced,int(seed),int(papers))
        st.warning('Dataset A 仅供开发调试，不作为最终独立测试。')
    else:
        try:samples=load_b()
        except Exception as exc:st.error(f'Dataset B 尚未就绪：{exc}');return
        st.warning('只有冻结方法和配置后才应运行 Dataset B；不要根据 B 的结果反复调参。')
    provider=st.selectbox('模型',['gpt','qwen'],key='ma_provider')
    mode=st.selectbox('输入模式',['image_only','context_aware'],key='ma_mode')
    ablation=st.selectbox('实验配置',ABLATIONS,key='ma_ablation')
    run_name=st.text_input('实验 ID',value=f'ma_{provider}_{mode}_{ablation}_{source}',key='ma_run_name')
    st.write(f'本次样本：{len(samples)} 张')
    if st.button('开始 / 断点续跑 Agent 实验',key='ma_start',disabled=not samples):
        bar=st.progress(0)
        try:
            result,metrics,folder=run(samples,provider,mode,ablation,run_name,lambda i,n:bar.progress(i/n))
            st.success(f'已完成 {len(result)}/{len(samples)} 张，保存至 {folder}')
            st.json({'overall':metrics['overall'],'cost':metrics['cost']})
        except Exception as exc:st.error(str(exc))
    st.divider()
    st.markdown('**人工标注与实验结果关联（离线分析）**')
    runs_dir=OUT/'runs'
    names=sorted(p.name for p in runs_dir.iterdir() if p.is_dir() and (p/'predictions.jsonl').exists()) if runs_dir.exists() else []
    selected=st.multiselect('选择需要比较的实验',names,key='ma_analysis_runs')
    if st.button('生成 250 张人工标注关联分析',disabled=not selected,key='ma_analyze'):
        rows,summary=export(selected,OUT/'annotation_agent_analysis')
        st.success(f'关联 {len(rows)} 条图片-实验记录。未匹配的图片不会编造标注。')
        st.dataframe(summary,use_container_width=True)
        st.caption('按 task_id(image_id, seed=42) 匹配；若盲标使用其他 seed，需修改映射。该样本是目的性抽样，统计只用于探索性分析。')
        st.download_button('下载关联 CSV',(OUT/'annotation_agent_analysis'/'annotation_prediction_join.csv').read_bytes(),'annotation_prediction_join.csv') if rows else None
