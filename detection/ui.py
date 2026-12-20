"""Default research workbench: one Baseline page and a fixed V8.1 implementation."""
import streamlit as st

def render():
    from . import simple_experiment_ui as ui
    page=st.radio('检测模块',['Baseline 实验','Agent 实验（V8.1）','消融实验'],horizontal=True,key='simple_detection_page')
    if page=='Baseline 实验':ui.baseline()
    elif page=='Agent 实验（V8.1）':ui.agent()
    else:ui.agent(ablation=True)
