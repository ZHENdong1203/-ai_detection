"""Shared, read-only result detail for Direct and enhanced Baselines.

Both entry points render the same metric cards, confusion matrix, group metrics,
error cases and downloads. No model or experiment runner is invoked here.
"""
from pathlib import Path
import json
from .benchmark import read_jsonl, resolve_image
from .experiment import evaluate
from .paired_evaluation import latest, valid, full_metrics
from .sample_manager import samples_for

METRIC_ITEMS = (
    ('accuracy', 'Accuracy'), ('precision_ai', 'AI Precision'),
    ('recall_ai', 'AI Recall'), ('human_fpr', 'Human FPR'),
    ('f1_ai', 'AI F1'), ('balanced_accuracy', 'Balanced Acc'),
    ('macro_f1', 'Macro F1'), ('auroc', 'AUROC'),
)

def load_result_detail(folder):
    """Recompute from saved records using the existing evaluation functions.

    Historical experiments are readable even if their original image files are
    missing. Full-manifest numbers are shown only when the manifest is present.
    """
    folder = Path(folder)
    config_path = folder / 'config.json'
    conf = (json.loads(config_path.read_text(encoding='utf-8-sig'))
            if config_path.is_file() else {})
    if not (folder / 'predictions.jsonl').is_file():
        raise FileNotFoundError('尚未生成 predictions.jsonl：' + folder.name)
    records = list(latest(read_jsonl(folder / 'predictions.jsonl')).values())
    results = [r for r in records if valid(r)]
    metrics = evaluate(results)
    metrics['auroc_note'] = 'AUROC uses explicit ai_score when available, otherwise confidence converted to AI score; uncalibrated, exploratory only.'
    manifest_error = None
    if conf.get('sample_set_id'):
        try:
            metrics['full_sample'] = full_metrics(records, samples_for(conf['sample_set_id']))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            manifest_error = '无法读取原冻结清单，全样本指标不可用：' + str(exc)
    else:
        manifest_error = '历史结果未记录冻结样本集；仅展示有效预测的描述性指标。'
    return {'config': conf, 'records': records, 'results': results,
            'metrics': metrics, 'manifest_error': manifest_error,
            'mistakes': [r for r in results if r['prediction'] != r['label']],
            'incomplete': [r for r in records if not valid(r)]}

def _pct(value, decimals=1):
    return 'N/A' if value is None else f'{value:.{decimals}%}'

def _label(value):
    return {0: 'Human', 1: 'AI'}.get(value, '未判定')

def _format_case(r):
    return f'{r["image_id"]} · {r.get("generator") or "Human"} / {r.get("mode") or "original"}'

def _show_image(st, r):
    image = resolve_image(r.get('image_path'))
    if image:
        st.image(str(image), use_container_width=True)
    else:
        st.warning('图片文件不存在或路径已迁移，仍可查看保存的预测与解释。')

def render_result_detail(folder, key='baseline_result'):
    """Render identical result details in every caller; key namespaces widgets."""
    import streamlit as st
    folder = Path(folder)
    try:
        detail = load_result_detail(folder)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.warning('读取保存的实验结果失败：' + str(exc))
        return None
    conf, metrics = detail['config'], detail['metrics']
    records, results = detail['records'], detail['results']
    overall = metrics['overall']
    st.caption(f'模型：{conf.get("model") or "未知"} · 输入：{conf.get("input_mode") or "未知"}')
    if detail['manifest_error']:
        st.warning(detail['manifest_error'])
    full = metrics.get('full_sample')
    if full:
        st.markdown('**全样本评价（失败、拒判、未执行均不计正确）**')
        st.dataframe([{'固定样本': full['n'], '有效预测': full['valid'],
                      '正确': full['correct'], 'Coverage': _pct(full['coverage']),
                      'Accuracy': _pct(full['accuracy']), 'Macro F1': _pct(full['macro_f1']),
                      'Balanced Acc': _pct(full['balanced_accuracy']),
                      'AI Recall': _pct(full['ai_recall']),
                      'Human FPR': _pct(full['human_fpr'], 2)}],
                      hide_index=True, use_container_width=True)
        if full['valid'] != full['n']:
            st.warning(f'覆盖率不足：{full["valid"]}/{full["n"]}。下方指标卡只统计有效预测，不能代替全样本指标。')
            with st.expander('全样本状态明细'):
                st.write(full['states'])
    st.markdown('**有效预测指标**')
    cols = st.columns(8)
    for col, (metric, title) in zip(cols, METRIC_ITEMS):
        col.metric(title, _pct(overall.get(metric), 2 if metric == 'human_fpr' else 1))
    st.caption('AUROC 基于 AI score（Direct 由自报 confidence 转换，增强方法由集成或投票等分数计算）；分数未校准，仅供探索性比较。若只有一种真实类别，AUROC 为 N/A。')
    st.caption(f'成功预测 {len(results)} 张；Human {overall["human"]} / AI {overall["ai"]}。单类样本时部分指标不可计算。')
    st.markdown('**混淆矩阵（行：真实标签；列：预测标签）**')
    st.dataframe([
        {'真实':'Human', '预测 Human':overall['tn'], '预测 AI':overall['fp']},
        {'真实':'AI', '预测 Human':overall['fn'], '预测 AI':overall['tp']},
    ], hide_index=True, use_container_width=True)
    st.markdown('**生成器 / Prompt 模式分组指标（AI 检出率）**')
    st.caption('按 GPT、Qwen、火山引擎及四种 Prompt 模式和 3×4 组合统计。各组只有 AI 图片，因此 AI Recall 可比较；不能将其作为二分类 Accuracy、Precision 或 AUROC。')
    if metrics['by_group']:
        st.dataframe([{'组别': group, **m} for group, m in metrics['by_group'].items()],
                     hide_index=True, use_container_width=True)
    else:
        st.info('暂无有效的 AI 图片分组指标。')
    mistakes = detail['mistakes']
    st.markdown(f'**错误案例：{len(mistakes)} 张**')
    if mistakes:
        opts = {r['image_id']: r for r in mistakes}
        selected_id = st.selectbox('选择误判图片', list(opts),
                                   format_func=lambda k: _format_case(opts[k]),
                                   key=key+'_mistake')
        r = opts[selected_id]
        a, b = st.columns([1,2])
        with a:
            _show_image(st, r)
        with b:
            st.write('真实标签：', _label(r.get('label')), '；预测：', _label(r.get('prediction')))
            st.write('模型解释：', r.get('reasoning', ''))
            st.write('Caption：', r.get('caption', ''))
            with st.expander('Context'):
                st.write(r.get('context', ''))
            if r.get('baseline_trace') or r.get('agent_trace'):
                with st.expander('本次误判的推理轨迹'):
                    st.json(r.get('baseline_trace') or r.get('agent_trace'))
    else:
        st.caption('有效预测中暂无误判。')
    if detail['incomplete']:
        with st.expander(f'失败 / 拒判等非有效记录：{len(detail["incomplete"])} 张'):
            st.dataframe([{'image_id':r.get('image_id'),'status':r.get('status'),
                           '真实标签':_label(r.get('label')),'预测':_label(r.get('prediction')),
                           '错误':r.get('error') or r.get('reasoning','')}
                          for r in detail['incomplete']], hide_index=True, use_container_width=True)
    # Preserve the original three per-run downloads. An additional raw-record
    # export is available when invalid rows would otherwise be omitted.
    st.download_button('下载本次指标 JSON', json.dumps(metrics,ensure_ascii=False,indent=2),
                       'metrics.json','application/json',key=key+'_metrics')
    st.download_button('下载逐图预测 JSONL', ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results),
                       'predictions.jsonl','application/json',key=key+'_predictions')
    if (folder/'errors.csv').exists():
        st.download_button('下载错误案例 CSV', (folder/'errors.csv').read_bytes(),
                           'errors.csv','text/csv',key=key+'_errors')
    if detail['incomplete']:
        st.download_button('下载完整预测记录（含失败 / 拒判）',
                           ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),
                           'predictions_all.jsonl','application/json',key=key+'_all_records')
    return detail

def render_trace(detail, key):
    """Extra per-image trace browser for the enhancement page only."""
    import streamlit as st
    rows = {r['image_id']: r for r in detail['records']}
    if not rows:
        return
    with st.expander('逐图查看预测、投票与推理轨迹'):
        iid = st.selectbox('图片 ID', list(rows), format_func=lambda k: _format_case(rows[k]),
                           key=key+'_trace_image')
        row = rows[iid]
        a, b = st.columns([1,2])
        with a:
            _show_image(st, row)
        with b:
            st.json({k:row.get(k) for k in ('label','prediction','status','ai_score','confidence',
                                          'reasoning','baseline_trace','agent_trace','error') if k in row})
