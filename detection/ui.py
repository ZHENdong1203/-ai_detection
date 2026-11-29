"""Streamlit benchmark interface. Does not alter generation or review data."""
import json
import shutil
import streamlit as st
from .benchmark import OUT,build_a,load_b,all_a_development,select_samples,read_jsonl
from .baseline import model_settings
from .error_analysis_ui import render as render_error_analysis
from .four_baseline_ui import render as render_four_baseline
from .experiment import run,evaluate
from .multi_agent_ui import render as render_multi_agent


def render():
    page = st.radio('检测模块', ['Benchmark 与人工标注', 'Multi-Agent 检测', 'Multi-Agent 消融实验', '人工证据分析'], horizontal=True, key='detection_page')
    if page == 'Multi-Agent 检测':
        from .agent_pages import render_agent
        render_agent()
        return
    if page == 'Multi-Agent 消融实验':
        from .agent_pages import render_ablation
        render_ablation()
        return
    if page == '人工证据分析':
        from .evidence_analysis_ui import render as render_evidence
        render_evidence()
        return
    st.header('AI 架构图检测 Benchmark')
    st.caption('Dataset A 全部用于开发与诊断；Dataset B 将作为独立最终测试集（预留）。不重新爬取或生成图片。')
    with st.expander('① 构建 / 更新 Dataset A',expanded=True):
        proxy=st.checkbox('允许将所有审核采纳的论文原图作为 Human 代理标签',value=False,
             help='默认仅使用 source_label=high_confidence_human 的原图作为 Human。勾选会包含尚未核实来源的原图，请在论文中说明。')
        st.info('固定划分：Dataset A 的所有图片均为开发集（Development）。不在 Dataset A 内划分正式测试集。')
        if st.button('从现有数据重建 Benchmark',type='primary'):
            items,excluded=build_a(proxy)
            split=all_a_development(items)
            st.success(f'生成 {len(split)} 条记录：Human {sum(r["label"]==0 for r in split)}，AI {sum(r["label"]==1 for r in split)}')
            st.write('排除情况：',excluded)
        path=OUT/'dataset_a_split.jsonl'
        if path.exists():
            items=read_jsonl(path)
            st.write(f'当前 Dataset A（全部开发集）：{len(items)} 条；Human {sum(r["label"]==0 for r in items)} / AI {sum(r["label"]==1 for r in items)}')
            if any(r.get('split')!='dev' for r in items):
                st.warning('检测到旧版 Dataset A 划分。请点击上方“从现有数据重建 Benchmark”更新为全部开发集。')
            st.download_button('下载 Benchmark JSONL',path.read_bytes(),'dataset_a_split.jsonl','application/json')
        else:
            items=[]
            st.info('请先点击“从现有数据重建 Benchmark”。')
    with st.expander('② Dataset B（预留）'):
        st.write('Dataset B 是独立最终测试集，不参与 Dataset A 的 Prompt 调整。后续将标注文件放入 data/dataset_b/labels.jsonl；图片路径相对于该文件目录。')
        st.code('{"image_path":"images/001.png","label":"Human","paper_id":"paper_001","caption":"","context":"","label_basis":"manual_annotation"}',language='json')
        if st.button('检查 Dataset B 是否已就绪'):
            try:st.success(f'检测到 {len(load_b())} 条 Dataset B 样本（本版不自动混入 Dataset A）')
            except Exception as exc:st.error(str(exc))
    st.subheader('③ Baseline 实验')
    if not items:return
    c1,c2=st.columns(2)
    with c1:provider=st.selectbox('检测模型',['gpt','qwen'],format_func=lambda x:{'gpt':'GPT 视觉模型','qwen':'Qwen-VL'}[x])
    with c2:input_mode=st.selectbox('输入方式',['image_only','context_aware'],format_func=lambda x:{'image_only':'Image-only','context_aware':'Image + Caption + Context'}[x])
    split='dev'
    st.caption('当前运行：Dataset A · 开发阶段评估。Dataset B 独立测试入口将在标注数据就绪后启用。')
    balanced=st.radio('评估方式',['balanced','full'],horizontal=True,format_func=lambda x:'平衡测试（每原图配 1 AI）' if x=='balanced' else '完整测试（全部 12 组）')
    max_papers=st.number_input('最多选择多少篇论文（0 = 全部）',min_value=0,value=30,step=10)
    sample_seed=st.number_input('样本选择种子',min_value=0,value=42,step=1,key='detection_sample_seed')
    selected=select_samples(items,split,balanced=='balanced',int(sample_seed),int(max_papers))
    st.write(f'本次选择：{len(selected)} 张；Human {sum(r["label"]==0 for r in selected)}，AI {sum(r["label"]==1 for r in selected)}')
    if not selected:st.warning('没有符合条件的图片；检查标签来源、数据划分和原图/AI 配对情况。');return
    _,_,model=model_settings(provider)
    st.caption('当前检测模型 ID：'+model+'。优先使用 DETECT_*_MODEL，亦支持 GPT_EVAL_MODEL / QWEN_MODEL。')
    run_name=st.text_input('实验 ID（同 ID 可断点续跑；修改配置必须换 ID）',value=f'{provider}_{input_mode}_{split}_{balanced}_seed{sample_seed}_n{max_papers}')
    if st.button('开始 / 继续 Baseline 检测',type='primary'):
        bar=st.progress(0);status=st.empty()
        def progress(done,total):
            bar.progress(done/total);status.caption(f'已处理 {done}/{total}')
        try:
            with st.spinner('正在调用检测 API，结果逐条保存；请保持页面运行。'):
                results,metrics,folder=run(selected,provider,input_mode,run_name,progress)
            st.success(f'完成 {len(results)}/{len(selected)} 张成功检测，结果目录：{folder}')
            st.session_state['detection_last_run']=run_name
        except Exception as exc:st.error(f'检测中断：{exc}。成功结果已保存，可使用相同实验 ID 继续。')
    st.subheader('④ 已保存的开发阶段实验结果')
    runs_dir=OUT/'runs'
    names=sorted((p.name for p in runs_dir.iterdir() if p.is_dir()),reverse=True) if runs_dir.exists() else []
    if not names:
        render_error_analysis()
        render_four_baseline()
        return
    preferred=st.session_state.get('detection_last_run')
    selected_run=st.selectbox('查看实验',names,index=names.index(preferred) if preferred in names else 0)
    folder=runs_dir/selected_run
    with st.expander('删除本次实验结果', expanded=False):
        st.warning('将永久删除该实验目录中的预测记录、指标、错误案例和运行配置。不会删除 Dataset A/B、原始图片或 AI 生成图片。此操作不可撤销。')
        st.write(f'准备删除：`{selected_run}`')
        confirm=st.checkbox('我确认永久删除上述实验结果',key='delete_confirm_'+selected_run)
        if st.button('永久删除此实验',type='secondary',disabled=not confirm,key='delete_run_'+selected_run):
            try:
                # Only allow direct children of the designated runs directory.
                safe_root=runs_dir.resolve(strict=True)
                safe_folder=folder.resolve(strict=True)
                if safe_folder.parent != safe_root or not safe_folder.is_dir() or folder.is_symlink():
                    raise ValueError('非法实验目录，已拒绝删除')
                shutil.rmtree(safe_folder)
                if st.session_state.get('detection_last_run')==selected_run:
                    st.session_state.pop('detection_last_run',None)
                st.success(f'已删除实验：{selected_run}')
                st.rerun()
            except Exception as exc:
                st.error(f'删除失败：{exc}')
    rows_by_id={}
    for r in read_jsonl(folder/'predictions.jsonl'):
        if r.get('status')=='ok':rows_by_id[r['image_id']]=r
    results=list(rows_by_id.values());metrics=evaluate(results)
    overall=metrics['overall']
    cols=st.columns(8)
    metric_items=[('accuracy','Accuracy'),('precision_ai','AI Precision'),
                  ('recall_ai','AI Recall'),('human_fpr','Human FPR'),
                  ('f1_ai','AI F1'),('balanced_accuracy','Balanced Acc'),
                  ('macro_f1','Macro F1'),('auroc','AUROC')]
    for col,(key,title) in zip(cols,metric_items):
        val=overall.get(key)
        if key=='human_fpr' and val is None:
            fp,tn=overall.get('fp'),overall.get('tn')
            if fp is not None and tn is not None and fp+tn>0:
                val=fp/(fp+tn)
        display='N/A' if val is None else (f'{val:.2%}' if key=='human_fpr' else f'{val:.1%}')
        col.metric(title,display)
    st.caption('AUROC 根据模型自报 confidence 转换成 AI 分数计算；该分数未经校准，仅供探索性比较。若只有一种真实类别，AUROC 为 N/A。')
    st.caption(f'成功预测 {len(results)} 张；Human {overall["human"]} / AI {overall["ai"]}。单类样本时部分指标不可计算。')
    st.markdown('**混淆矩阵（行：真实标签；列：预测标签）**')
    st.dataframe([{'真实':'Human','预测 Human':overall['tn'],'预测 AI':overall['fp']},
                  {'真实':'AI','预测 Human':overall['fn'],'预测 AI':overall['tp']}],hide_index=True,use_container_width=True)
    st.markdown('**生成器 / Prompt 模式分组指标（AI 检出率）**')
    st.caption('按 GPT、Qwen、火山引擎及四种 Prompt 模式和 3×4 组合统计。各组只有 AI 图片，因此 AI Recall 可比较；不能将其作为二分类 Accuracy、Precision 或 AUROC。')
    st.dataframe([{'组别':k,**v} for k,v in metrics['by_group'].items()],hide_index=True,use_container_width=True)
    mistakes=[r for r in results if r['label']!=r['prediction']]
    st.markdown(f'**错误案例：{len(mistakes)} 张**')
    if mistakes:
        opts={r['image_id']:r for r in mistakes}
        selected_id=st.selectbox('选择误判图片',list(opts),format_func=lambda k:f'{k} · {opts[k].get("generator") or "Human"} / {opts[k].get("mode") or "original"}')
        r=opts[selected_id]
        a,b=st.columns([1,2])
        with a:st.image(r['image_path'],use_container_width=True)
        with b:
            st.write('真实标签：','AI' if r['label'] else 'Human','；预测：','AI' if r['prediction'] else 'Human')
            st.write('模型解释：',r.get('reasoning',''))
            st.write('Caption：',r.get('caption',''))
            with st.expander('Context'):st.write(r.get('context',''))
    st.download_button('下载本次指标 JSON',json.dumps(metrics,ensure_ascii=False,indent=2),'metrics.json','application/json')
    st.download_button('下载逐图预测 JSONL',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results),'predictions.jsonl','application/json')
    if (folder/'errors.csv').exists():st.download_button('下载错误案例 CSV',(folder/'errors.csv').read_bytes(),'errors.csv','text/csv')
    render_error_analysis()
    render_four_baseline()
