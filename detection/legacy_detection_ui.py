from .sampling_ui import preview_samples
from .benchmark import sample_fingerprint
"""Streamlit benchmark interface. Does not alter generation or review data."""
import json
import shutil
import streamlit as st
from .benchmark import OUT,build_a,load_b,all_a_development,select_samples,read_jsonl
from .baseline import model_settings
from .error_analysis_ui import render as render_error_analysis
from .four_baseline_ui import render as render_four_baseline
from .experiment import run
from .multi_agent_ui import render as render_multi_agent


def render():
    page = st.radio('检测模块', ['Benchmark 与人工标注', '统一实验样本集', '增强 Baseline 与对比', 'Multi-Agent 检测', 'Multi-Agent 消融实验', '人工证据分析', 'OpenCV 视觉分析'], horizontal=True, key='detection_page')
    if page == '统一实验样本集':
        from .sample_set_ui import manager
        manager();return
    if page == '增强 Baseline 与对比':
        from .enhanced_baseline_ui import render as render_enhanced
        render_enhanced();return
    if page == 'OpenCV 视觉分析':
        from .visual_analysis_ui import render_visual_analysis
        render_visual_analysis()
        return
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
    c1,c2=st.columns(2)
    with c1:provider=st.selectbox('检测模型',['gpt','qwen'],format_func=lambda x:{'gpt':'GPT 视觉模型','qwen':'Qwen-VL'}[x])
    with c2:input_mode=st.selectbox('输入方式',['image_only','context_aware'],format_func=lambda x:{'image_only':'Image-only','context_aware':'Image + Caption + Context'}[x])
    from .sample_set_ui import active_samples
    selected=active_samples('baseline')
    if selected:
        _,_,model=model_settings(provider)
        st.caption('当前检测模型 ID：'+model)
        reuse=st.checkbox('复用经过 SHA256 和配置验证的历史 Baseline 结果',value=True)
        run_name=st.text_input('实验 ID（相同配置可续跑）',value=f'{provider}_{input_mode}_{selected[0]["sample_set_id"]}',key=f'baseline_{provider}_{input_mode}_{selected[0]["sample_set_id"]}')
        if st.button('开始 / 继续 Baseline 检测',type='primary'):
            bar=st.progress(0);status=st.empty()
            def progress(done,total):
                bar.progress(done/total);status.caption(f'已处理 {done}/{total}')
            try:
                results,metrics,folder=run(selected,provider,input_mode,run_name,progress,reuse_history=reuse)
                st.success(f'完成 {len(results)}/{len(selected)} 张；复用历史 {metrics["reused_history"]} 张')
                st.session_state['detection_last_run']=run_name
            except Exception as exc:st.error(f'检测中断：{exc}')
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
    from .baseline_result_ui import render_result_detail
    render_result_detail(folder,key='direct_detail_'+selected_run)
    render_error_analysis()
    render_four_baseline()
