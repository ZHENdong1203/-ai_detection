"""Standalone, read-only annotation agreement visualization."""
import io
import json
import zipfile
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from . import annotation_workflow as aw
from .benchmark import OUT
from .annotation_agreement_report import build_report, manifest_ids

COLORS = ('#376db6', '#df8351', '#76a58b')
CHART_CONFIG = {'displaylogo': False, 'toImageButtonOptions': {'format': 'svg', 'scale': 2}}


def _pct(v):
    return 'N/A' if v is None else f'{v:.2%}'


def _num(v):
    return 'N/A' if v is None else f'{v:.3f}'


def _heatmap(result, title, labels=None):
    labels = labels or [str(x) for x in result['categories']]
    fig = go.Figure(go.Heatmap(z=result['matrix'], x=labels, y=labels,
                               text=result['matrix'], texttemplate='%{text}',
                               colorscale='Blues', zmin=0,
                               hovertemplate='A01: %{y}<br>A02: %{x}<br>Count: %{z}<extra></extra>'))
    fig.update_layout(title=title, xaxis_title='A02', yaxis_title='A01',
                      height=360, margin=dict(l=20, r=20, t=55, b=30))
    fig.update_yaxes(autorange='reversed')
    return fig


def _bar(x, series, title, ytitle, percent=False):
    fig = go.Figure()
    for i, (name, values) in enumerate(series):
        fig.add_bar(name=name, x=x, y=values, marker_color=COLORS[i % len(COLORS)])
    fig.update_layout(title=title, barmode='group', yaxis_title=ytitle, height=350,
                      legend=dict(orientation='h', y=-.22), margin=dict(l=20, r=20, t=55, b=70))
    if percent:
        fig.update_yaxes(range=[0, 1], tickformat='.0%')
    return fig


def _chart(fig, key):
    st.plotly_chart(fig, width='stretch', config=CHART_CONFIG, key=key)


def _summary_rows(report):
    names = [('source', '来源（三分类，含 Unsure）'), ('binary_source', '来源（二分类，排除 Unsure）'),
             ('anomaly', '异常（仅 Yes/No）'), ('anomaly_all', '异常（三分类，含 Uncertain）')]
    return [{'指标': label, '有效配对数': report[k]['n'], '一致数': report[k]['same'],
             '分歧数': report[k]['different'], 'Agreement': report[k]['agreement'],
             'Cohen Kappa': report[k]['kappa']} for k, label in names]


def _export(report):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('agreement_summary.csv', pd.DataFrame(_summary_rows(report)).to_csv(index=False).encode('utf-8-sig'))
        z.writestr('evidence_agreement.csv', pd.DataFrame(report['dimensions']).to_csv(index=False).encode('utf-8-sig'))
        z.writestr('paired_annotations.csv', pd.DataFrame(report['detail']).to_csv(index=False).encode('utf-8-sig'))
        for k in ('source', 'binary_source', 'anomaly', 'anomaly_all', 'confidence'):
            item = report[k]
            matrix = pd.DataFrame(item['matrix'], columns=item['categories'], index=item['categories'])
            matrix.index.name = 'A01 / A02'
            z.writestr(k+'_matrix.csv', matrix.to_csv().encode('utf-8-sig'))
        z.writestr('agreement_report.json', json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return buffer.getvalue()


def render():
    st.header('人工标注一致性 · A01 / A02')
    st.caption('读取历史人工盲标，按 task_id 独立配对；不依赖 Baseline、冻结 160 张实验集或模型 API，不修改原始数据。')
    label_path = aw.ROOT / 'image_labels.jsonl'
    if not label_path.is_file():
        st.warning('尚未找到标注文件 data/detection/annotation_v2/image_labels.jsonl。请保留或恢复原始人工标注目录。')
        return
    default_manifest = OUT / 'four_baseline_analysis' / 'annotation_samples.csv'
    options = ['原始标注清单（本地）', '全部历史标注任务'] if default_manifest.is_file() else ['全部历史标注任务']
    options.append('上传原始标注清单 CSV')
    selected = st.radio('分析范围', options, horizontal=True, key='agreement_scope')
    scope = None
    try:
        if selected == '原始标注清单（本地）':
            scope = manifest_ids(default_manifest.read_bytes())
        elif selected == '上传原始标注清单 CSV':
            uploaded = st.file_uploader('选择 annotation_samples.csv（包含 image_id 或 task_id）',
                                        type=['csv'], key='agreement_manifest')
            if uploaded is None:
                return
            scope = manifest_ids(uploaded.getvalue())
        report = build_report(aw.records('image_labels'), aw.records('visual_evidence'), scope)
    except (OSError, ValueError, TypeError) as exc:
        st.error(f'无法读取标注数据：{exc}')
        return
    a = report['audit']
    if scope is None:
        st.info('当前统计全部历史任务。如历史存在多个批次，请上传原始 250 张清单以限定论文样本；不自动截取或补齐为 250。')
    elif len(scope) != 250:
        st.warning(f'当前清单含 {len(scope)} 个去重任务，并非 250；请核实是否为论文使用的原始批次。')
    cols = st.columns(4)
    cols[0].metric('A01 已完成', a['A01'])
    cols[1].metric('A02 已完成', a['A02'])
    cols[2].metric('双人共同完成', a['paired'])
    cols[3].metric('仅单人完成', a['only_A01']+a['only_A02'])
    st.caption(f'范围内任务数：{a["scope_size"] if a["scope_size"] is not None else "全部历史"} · '
               f'仅 A01：{a["only_A01"]} · 仅 A02：{a["only_A02"]} · '
               f'重复 task/reviewer 记录：{a["duplicate_task_reviewer"]}（取最新）')
    if not a['paired']:
        st.warning('此范围内没有双人共同完成的任务，无法计算一致性。')
        return
    if scope is not None and a['paired'] != len(scope):
        st.warning(f'清单中仍有 {len(scope)-a["paired"]} 个任务未完成双人配对。')
    source = report['source']; binary = report['binary_source']; anomaly = report['anomaly']
    st.subheader('来源判断一致性')
    cols = st.columns(4)
    cols[0].metric('来源一致率（含 Unsure）', _pct(source['agreement']))
    cols[1].metric('Cohen’s κ（三分类）', _num(source['kappa']))
    cols[2].metric('二分类一致率', _pct(binary['agreement']))
    cols[3].metric('Cohen’s κ（二分类）', _num(binary['kappa']))
    st.caption(f'三分类有效配对 {source["n"]} 张；一致 {source["same"]} 张、分歧 {source["different"]} 张。'
               f'二分类仅双方均判断 Human/AI 的 {binary["n"]} 张。'
               f'无效或缺失来源标签 {a["excluded_invalid_source"]} 张。κ 无法定义时显示 N/A。')
    left, right = st.columns(2)
    with left:
        _chart(_heatmap(source, 'Source agreement / 来源判断矩阵'), 'agreement_source_heatmap')
    with right:
        matrix = source['matrix']
        _chart(_bar(source['categories'], [('A01', [sum(row) for row in matrix]),
                  ('A02', [sum(row[i] for row in matrix) for i in range(len(matrix))])],
                  'Source labels / 来源标签分布', 'Images'), 'agreement_source_distribution')
    st.subheader('异常与置信度')
    cols = st.columns(4)
    cols[0].metric('异常判断一致率（Yes/No）', _pct(anomaly['agreement']))
    cols[1].metric('异常 Cohen’s κ', _num(anomaly['kappa']))
    cols[2].metric('A01 平均置信度', _num(report['confidence']['mean']['A01']))
    cols[3].metric('A02 平均置信度', _num(report['confidence']['mean']['A02']))
    st.caption(f'异常二分类有效配对 {anomaly["n"]} 张，排除 uncertain / 缺失；热力图保留 uncertain。'
               '置信度为 1–5 的主观判断强度，不代表准确率。')
    left, right = st.columns(2)
    with left:
        _chart(_heatmap(report['anomaly_all'], 'Anomaly agreement / 异常判断矩阵',
                        ['No', 'Yes', 'Uncertain']), 'agreement_anomaly_heatmap')
    with right:
        conf = report['confidence']
        matrix = conf['matrix']
        _chart(_bar([str(x) for x in conf['categories']], [('A01', [sum(row) for row in matrix]),
                  ('A02', [sum(row[i] for row in matrix) for i in range(len(matrix))])],
                  'Confidence / 置信度分布（双方均有效）', 'Images'), 'agreement_confidence')
    st.subheader('V1–V7 视觉证据一致性')
    st.caption(f'双方均填写有效证据的配对任务：{a["evidence_paired"]}/{a["paired"]}。'
               '同一图片、同一维度重复记录去重。只统计 anomaly 正例；缺少记录不等于确认无异常。'
               'Jaccard = 双方均记录 / 至少一方记录；无正例时 N/A。记录状态 κ 仅描述记录行为，不是异常真值一致性。')
    if not a['evidence_paired']:
        st.info('暂无双方均记录证据的任务，不能计算 V1–V7 一致性。')
    dims = report['dimensions']
    x = [d['维度'] for d in dims]
    left, right = st.columns(2)
    with left:
        _chart(_bar(x, [('Both', [d['双方均记录'] for d in dims]), ('A01 only', [d['仅A01记录'] for d in dims]),
                        ('A02 only', [d['仅A02记录'] for d in dims])],
                    'Recorded anomalies / 正例重叠', 'Images'), 'agreement_evidence_counts')
    with right:
        _chart(_bar(x, [('Jaccard', [d['Jaccard'] for d in dims])],
                    'Jaccard / 正例记录重叠率', 'Jaccard', True), 'agreement_evidence_jaccard')
    st.dataframe(pd.DataFrame(dims), hide_index=True, width='stretch',
                 column_config={k: st.column_config.NumberColumn(format='%.3f')
                                for k in ('Jaccard','记录状态一致率','记录状态Kappa')})
    st.subheader('逐图配对与分歧')
    detail = pd.DataFrame(report['detail'])
    filt = st.radio('筛选配对结果', ['全部', '来源分歧', '来源一致', '来源无效 / 缺失'],
                    horizontal=True, key='agreement_detail_filter')
    if filt == '来源分歧':
        detail = detail[detail['来源一致'].eq(False)]
    elif filt == '来源一致':
        detail = detail[detail['来源一致'].eq(True)]
    elif filt == '来源无效 / 缺失':
        detail = detail[detail['来源一致'].isna()]
    st.dataframe(detail, hide_index=True, width='stretch')
    st.caption('论文一致性统计（各指标按各自有效配对数计算；不等同于分类准确率）')
    st.dataframe(pd.DataFrame(_summary_rows(report)), hide_index=True, width='stretch',
                 column_config={'Agreement': st.column_config.NumberColumn(format='percent'),
                                'Cohen Kappa': st.column_config.NumberColumn(format='%.3f')})
    st.download_button('下载一致性报告（CSV + JSON ZIP）', _export(report),
                       'annotation_agreement_report.zip', 'application/zip', key='agreement_export')
    st.caption('图表工具栏支持下载 SVG 矢量图；样本为目的性抽样，统计不代表总体异常发生率。')
