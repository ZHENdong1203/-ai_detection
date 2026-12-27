"""Read-only experiment diagnostics plus explicit manual evidence annotation."""
import json
from pathlib import Path
import streamlit as st
from .ui_display import arrow_safe_records
from .error_analysis import list_runs, load_run, summarize, compare_runs, csv_bytes
from .evidence import (read_annotations, save_annotation, EVIDENCE_TYPES, SUPPORTS, RELIABILITY)


def render():
    st.subheader('⑤ 错误分析与证据体系')
    st.caption('读取历史预测，不会调用 GPT/Qwen API。人工证据标注与预测记录分开保存。')
    names = list_runs()
    if not names:
        st.info('尚无可分析的实验，请先运行 Direct VLM Baseline。')
        return
    selected = st.selectbox('选择实验', names, key='diagnostic_run')
    config, rows = load_run(selected)
    st.caption(f'模型：{config.get("model", "未知")} · 输入：{config.get("input_mode", "未知")} · 记录数：{len(rows)}')
    summary = summarize(rows)
    columns = st.columns(6)
    for col, kind in zip(columns, ('TP', 'TN', 'FP', 'FN', 'execution_error', 'unknown')):
        col.metric(kind, summary[kind])
    left, right, third = st.columns(3)
    with left:
        types = st.multiselect('错误类型', list(summary), default=['FN', 'FP'], key='diagnostic_types')
    with right:
        generators = sorted({str(r.get('generator') or 'Human') for r in rows})
        chosen_generators = st.multiselect('生成器', generators, default=generators, key='diagnostic_generators')
    with third:
        modes = sorted({str(r.get('mode') or 'original') for r in rows})
        chosen_modes = st.multiselect('生成 Prompt 模式', modes, default=modes, key='diagnostic_modes')
    filtered = [r for r in rows if r['error_type'] in types and
                str(r.get('generator') or 'Human') in chosen_generators and
                str(r.get('mode') or 'original') in chosen_modes]
    st.write(f'筛选结果：{len(filtered)} 张')
    st.dataframe([{'image_id': r.get('image_id'), '类型': r['error_type'],
                   '生成器': r.get('generator') or 'Human', '模式': r.get('mode') or 'original',
                   '模型理由': r.get('reasoning', '')[:180], '错误': r.get('error', '')[:100]}
                  for r in filtered], hide_index=True, width="stretch")
    if filtered:
        st.download_button('导出筛选结果 CSV', csv_bytes(filtered), f'{selected}_analysis.csv', 'text/csv')
        options = {r['image_id']: r for r in filtered}
        image_id = st.selectbox('查看图片和人工证据标注', list(options), key='diagnostic_image')
        row = options[image_id]
        a, b = st.columns([1, 2])
        with a:
            path = Path(row.get('image_path') or '')
            if path.is_file():
                st.image(str(path), width="stretch")
            else:
                st.warning('图片文件不存在')
        with b:
            st.write('错误类型：', row['error_type'])
            st.write('模型理由：', row.get('reasoning', ''))
            with st.expander('模型原始响应'):
                st.code(row.get('raw_response', '旧实验未保存原始响应'), language='json')
            with st.expander('Caption / Context'):
                st.write('Caption：', row.get('caption', ''))
                st.write('Context：', row.get('context', ''))
        annotations = [x for x in read_annotations().values() if x.get('image_id') == image_id]
        with st.expander(f'人工证据标注（已有 {len(annotations)} 条）', expanded=False):
            if annotations:
                st.dataframe(arrow_safe_records(annotations), width="stretch")
            with st.form('evidence_form_' + image_id):
                reviewer = st.text_input('标注者代号（必填）')
                evidence_type = st.selectbox('证据类别', EVIDENCE_TYPES)
                observation = st.text_area('实际观察到的证据（必填）')
                supports = st.selectbox('模型声称支持的类别', SUPPORTS)
                verified = st.selectbox('是否确认观察存在', ['unreviewed', 'yes', 'no', 'uncertain'])
                discriminative = st.selectbox('是否具备来源区分能力', ['unreviewed', 'yes', 'no', 'uncertain'])
                reliability = st.selectbox('可靠程度', RELIABILITY)
                location = st.text_input('证据位置（可选：左上角、模块名称、箭头等）')
                notes = st.text_area('备注（可选）')
                submitted = st.form_submit_button('保存人工标注')
                if submitted:
                    try:
                        if not reviewer.strip() or not observation.strip():
                            raise ValueError('标注者和观察内容不能为空')
                        import uuid
                        save_annotation({'annotation_id': str(uuid.uuid4()), 'image_id': image_id,
                            'experiment': selected, 'reviewer': reviewer.strip(), 'evidence_type': evidence_type,
                            'observation': observation.strip(), 'supports': supports, 'verified': verified,
                            'discriminative': discriminative, 'reliability': reliability,
                            'location': location, 'notes': notes})
                        st.success('证据已保存（不修改原始预测结果）')
                    except Exception as exc:
                        st.error(str(exc))
    st.markdown('**跨实验逐图对比**')
    other_names = [name for name in names if name != selected]
    if other_names:
        other = st.selectbox('对比实验', other_names, key='diagnostic_comparison')
        other_config, other_rows = load_run(other)
        comparison = compare_runs(rows, other_rows)
        st.caption(f'仅对齐相同 image_id、真实标签和图片路径；共 {len(comparison)} 张可比较图片。')
        changes = {kind: sum(r['change'] == kind for r in comparison) for kind in
                   ('corrected', 'regressed', 'unchanged_correct', 'unchanged_wrong')}
        st.write(changes)
        st.dataframe(comparison, hide_index=True, width="stretch")
        if comparison:
            st.download_button('下载跨实验对比 CSV', csv_bytes(comparison),
                               f'{selected}_vs_{other}.csv', 'text/csv')
    st.markdown('**人工证据记录导出**')
    all_annotations = list(read_annotations().values())
    if all_annotations:
        st.download_button('下载全部人工证据 JSON', json.dumps(all_annotations, ensure_ascii=False, indent=2),
                           'manual_evidence.json', 'application/json')
