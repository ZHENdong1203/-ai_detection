"""Read-only full Dataset A comparison, embedded in the existing workbench."""
from pathlib import Path
import csv
from decimal import Decimal, ROUND_HALF_UP

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / 'data/detection/enhancement_comparison/metrics.csv'
METHODS = [('gpt','GPT Baseline','原始对照'),('OR','Ensemble · OR','多模型融合'),('SC5','Self-Consistency · SC-5','五次多数投票'),('MultiStep','Single VLM · Multi-Step','分阶段证据分析')]
MODES = [('image_only','Image-only','仅输入图片',1039),('context_aware','Context-aware','图片 + 图注 + 上下文',1040)]

def percent(v):
    return str((Decimal(str(v))*100).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))+'%'

def load_metrics(path=METRICS):
    rows={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            key=(r['input_mode'],r['method'])
            if key in rows: raise ValueError('重复指标记录: '+str(key))
            rows[key]=r
    for mode,_,_,n in MODES:
        for method,_,_ in METHODS:
            r=rows[(mode,method)]
            if int(r['n'])!=n or int(r['TP'])+int(r['FN'])!=n-80 or int(r['TN'])+int(r['FP'])!=80:
                raise ValueError('样本数不符合全量共同样本口径: '+str((mode,method)))
            for field in ('ai_recall','macro_f1','human_fpr'):
                if not 0<=float(r[field])<=1: raise ValueError('无效指标: '+field)
    return rows

def render():
    import streamlit as st
    import pandas as pd
    import altair as alt
    try:
        rows = load_metrics()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f'无法读取全量实验指标：{exc}')
        return
    st.header('Baseline 增强方法对比')
    st.caption('Dataset A · 1,040 张科研架构图（80 Human / 960 AI）')
    st.subheader('AI 图片检出率')
    labels = [label for _, label, _ in METHODS]
    colors = ['#8C9BAA', '#7397B6', '#B49AC8', '#23765F']
    columns = st.columns(2, gap='medium')
    for col, (mode, title, desc, n) in zip(columns, MODES):
        with col:
            st.markdown(f'**{title}**')
            st.caption(f'{desc} · {n:,} 张共同有效样本')
            frame = pd.DataFrame([dict(Method=label, Recall=float(rows[mode, method]['ai_recall']), Display=percent(rows[mode, method]['ai_recall']), TP=int(rows[mode, method]['TP']), FN=int(rows[mode, method]['FN'])) for method,label,_ in METHODS])
            base = alt.Chart(frame).encode(y=alt.Y('Method:N', sort=labels, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=12, ticks=False, domain=False)), x=alt.X('Recall:Q', scale=alt.Scale(domain=[0,.5]), axis=alt.Axis(format='.0%', values=[0,.1,.2,.3,.4,.5], title=None, grid=True)), tooltip=[alt.Tooltip('Method:N',title='方法'),alt.Tooltip('Recall:Q',title='AI Recall',format='.2%'),alt.Tooltip('TP:Q',title='检出'),alt.Tooltip('FN:Q',title='漏检')])
            bars = base.mark_bar(size=24, cornerRadiusEnd=3).encode(color=alt.Color('Method:N',scale=alt.Scale(domain=labels,range=colors),legend=None))
            text = base.mark_text(align='left',dx=7,fontSize=12).encode(text='Display:N')
            chart = (bars + text).properties(height=190).configure_view(stroke=None).configure_axis(gridColor='#E5E7EB')
            st.altair_chart(chart, use_container_width=True)
    st.subheader('核心实验结果')
    records=[]
    for method,label,_ in METHODS:
        record=[label]
        for mode,*_ in MODES:
            record.extend(float(rows[mode,method][key])*100 for key in ('ai_recall','macro_f1','human_fpr'))
        records.append(record)
    columns=pd.MultiIndex.from_tuples([('方法','')]+[(title,metric) for _,title,_,_ in MODES for metric in ('Recall ↑','Macro-F1 ↑','FPR ↓')])
    table=pd.DataFrame(records,columns=columns).set_index(('方法',''))
    table.index.name='方法'
    st.table(table.style.format('{:.2f}%'))
    st.markdown('**主要发现：** 多步推理的 AI 检出率最高，但人工图误报也明显增加；模型融合与重复投票的收益有限。')
