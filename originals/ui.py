import os, subprocess, sys
import streamlit as st
from . import pipeline as core

def run_job(args):
    with st.status('任务执行中，请等待完成…', expanded=True) as status:
        log = st.empty()
        lines = []
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        process = subprocess.Popen([sys.executable, '-u', '-m', 'originals.entrypoints', *args],
                                   cwd=core.PROJECT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in process.stdout:
            lines.append(line.rstrip())
            log.code('\n'.join(lines[-60:]), language=None)
        code = process.wait()
        status.update(label='任务完成，请点击刷新数据查看结果' if code == 0 else '任务失败，请查看上方日志',
                      state='complete' if code == 0 else 'error')


def render_page():
    candidates=core.unique_rows(core.CANDIDATES,'candidate_id')
    years=[2024,2025]
    st.subheader('论文原图提取与审核 · 2024–2025')
    st.caption('独立数据目录 data/original_2024_2025。论文原图的绘制方式未经核实。')
    stage=st.radio('操作步骤',['① 采集与提取','② 架构图初审', '③ 导出专家复审'],horizontal=True,key='original_stage')
    if stage=='① 采集与提取':
        a,b,c=st.columns(3)
        conferences=a.multiselect('会议来源',['ICLR','CVPR','ICML'],default=['ICLR','CVPR','ICML'])
        limit=b.number_input('每个会议每年新增架构图候选论文目标',1,10000,20)
        dpi=c.selectbox('提取清晰度 DPI',[150,200,300],index=1)
        sources={'ICLR':'iclr-web','CVPR':'cvf','ICML':'icml-web'}
        st.caption(f'当前计划：{len(conferences)} 个会议 × {len(years)} 年 × {limit} 篇，最多新增 {len(conferences)*len(years)*limit} 篇论文。')
        st.caption('按年份隔离提取；已采集论文和已提取候选会自动跳过。抓取结果受网站和 PDF 可用性影响。')
        st.info('采集时先检查 PDF 图注与图形区域，仅有架构图证据的论文计入目标。筛选会漏掉部分论文，不保证候选正确；可能需下载检查远多于目标数量的论文。旧论文保留，新规则仅用于新增采集。')
        if st.button('采集论文',type='primary',disabled=not conferences):
            for conference in conferences:
                st.write(f'正在采集 {conference}')
                run_job(['crawl','--source',sources[conference],'--limit',str(limit)])
        if st.button('从已下载论文提取架构图候选'):
            run_job(['extract','--dpi',str(dpi)])
    group={k:v for k,v in candidates.items() if v['year'] in years}
    if stage != '① 采集与提取':
        from .original_review import render
        render(group, stage == '③ 导出专家复审')
