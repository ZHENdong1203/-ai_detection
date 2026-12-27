"""Default research workbench: one Baseline page and configurable V8.1/V8.2 implementations."""
import streamlit as st

def render():
    from . import simple_experiment_ui as ui
    if st.session_state.get('simple_detection_page') in ('Agent 实验（V8.1）','Agent 实验（V8.2）'):
        st.session_state['simple_detection_page']='Agent 实验'
    page=st.radio('检测模块',['Baseline 实验','Agent 实验','消融实验','人工标注一致性','Dataset B 独立测试'],horizontal=True,key='simple_detection_page')
    if page=='Baseline 实验':ui.baseline()
    elif page=='Agent 实验':ui.agent()
    elif page=='消融实验':ui.agent(ablation=True)
    elif page=='Dataset B 独立测试':
        from .dataset_b_ui import render as render_b
        render_b()
    else:
        from .annotation_agreement_ui import render as render_agreement
        render_agreement()
