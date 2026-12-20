"""Four-baseline paired analysis and rigorous two-stage human annotation UI."""
import uuid
import json
from pathlib import Path
import streamlit as st
from .benchmark import OUT
from .error_analysis import list_runs
from .four_baseline import SLOTS, analyze, export, to_csv
from .annotation_workflow import (CATEGORIES, agreement, export_zip, image_label,
                                  records, resolve_image, save, task_manifest, delete_visual_evidence)

SLOT_NAMES = {'gpt_image':'GPT · 仅图片', 'gpt_context':'GPT · 图片+文本',
              'qwen_image':'Qwen · 仅图片', 'qwen_context':'Qwen · 图片+文本'}


def _label_name(v):
    return {'Human':'Human（人工绘制）','AI':'AI（AI 生成）','Unsure':'Unsure（无法判断）'}[v]


def _remember_selected_task():
    """Selectbox changes are captured before widgets are instantiated."""
    task = st.session_state.get('annotation_current_task')
    if task:
        st.session_state['annotation_active_task_persistent'] = task


def _save_image_label(task, reviewer):
    prefix = f'image_{task}_{reviewer}_'
    save('image_labels', dict(
        record_id=f'{task}|{reviewer}', task_id=task, reviewer=reviewer,
        human_prediction=st.session_state[prefix+'guess'],
        confidence=st.session_state[prefix+'confidence'],
        has_anomaly=st.session_state[prefix+'anomaly'],
        overall_reason=st.session_state[prefix+'reason'].strip(), status='completed'))
    st.session_state['annotation_active_task_persistent'] = task
    st.session_state['annotation_notice'] = ('success', '图片级盲标已保存')


def _add_evidence(task, reviewer):
    prefix = f'evidence_{task}_{reviewer}_'
    observation = st.session_state[prefix+'observation'].strip()
    location = st.session_state[prefix+'location'].strip()
    if not observation or not location:
        st.session_state['annotation_notice'] = ('error', '请填写具体观察和位置')
        return
    eid = str(uuid.uuid4())
    save('visual_evidence', dict(
        record_id=eid, evidence_id=eid[:8], task_id=task, reviewer=reviewer,
        category=st.session_state[prefix+'category'], observation=observation,
        location=location, evidence_type=st.session_state[prefix+'type'],
        strength=st.session_state[prefix+'strength'], supports=st.session_state[prefix+'supports'],
        notes=st.session_state[prefix+'notes']))
    st.session_state['annotation_active_task_persistent'] = task
    st.session_state['annotation_notice'] = ('success', '视觉证据已添加到当前图片')


def _delete_evidence(record_id, task, reviewer):
    ok = delete_visual_evidence(record_id, task, reviewer)
    st.session_state['annotation_active_task_persistent'] = task
    st.session_state['annotation_notice'] = ('success', '视觉证据已物理删除') if ok else ('error', '删除失败：记录不属于当前图片或标注者')



def _save_reasoning_review(task, reviewer, slot):
    """Persist before Streamlit rerenders; keep the active image unchanged."""
    prefix = f'reasoning_{task}_{reviewer}_{slot}_'
    claim = (st.session_state.get(prefix + 'claim') or '').strip()
    if not claim:
        st.session_state['reasoning_notice'] = ('error', task, slot, '请填写需要核查的具体模型陈述。')
        return
    record = dict(task_id=task, reviewer=reviewer, baseline=slot,
                  model_claim=claim,
                  claim_category=st.session_state[prefix + 'category'],
                  verifiable=st.session_state[prefix + 'verifiable'],
                  supported_by_image=st.session_state[prefix + 'supported'],
                  discriminative_value=st.session_state[prefix + 'discriminative'],
                  error_type=st.session_state[prefix + 'error_type'],
                  notes=(st.session_state.get(prefix + 'note') or '').strip())
    # A second click with unchanged form content should not create a duplicate.
    import hashlib, json
    signature = hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    last = st.session_state.get('reasoning_last_saved')
    if last == signature:
        st.session_state['reasoning_notice'] = ('success', task, slot, '这条核查已经保存，无需重复提交。')
        return
    try:
        rid = str(uuid.uuid4())
        saved = save('reasoning_reviews', dict(record, record_id=rid, claim_id=rid[:8]))
        # Verify persistence, not just that save() returned.
        if not any(r.get('record_id') == rid for r in records('reasoning_reviews')):
            raise IOError('保存后未能从核查文件中读取该记录')
    except Exception as exc:
        st.session_state['reasoning_notice'] = ('error', task, slot, f'保存失败：{exc}')
        return
    st.session_state['reasoning_last_saved'] = signature
    st.session_state['annotation_active_task_persistent'] = task
    st.session_state['reasoning_notice'] = ('success', task, slot, f'保存成功，记录编号：{saved["claim_id"]}')


def render():
    st.subheader('四 Baseline 联合分析与双人盲标')
    st.caption('先分析同一批图片的四组预测，再对同一张图片独立盲标；模型预测、来源标签和抽样类别在盲标阶段隐藏。')
    names=[]
    for n in list_runs():
        cp=OUT/'runs'/n/'config.json'
        try:
            if not cp.exists() or json.loads(cp.read_text(encoding='utf-8-sig')).get('method','baseline')=='baseline':names.append(n)
        except (OSError,ValueError):continue
    if not names:
        st.info('请先将四组实验的 predictions.jsonl 放入 data/detection/runs/<实验名>/。')
        return
    selections = {}
    cols = st.columns(2)
    for i, slot in enumerate(SLOTS):
        with cols[i % 2]:
            selections[slot] = st.selectbox(SLOT_NAMES[slot], names, index=min(i,len(names)-1), key='four_'+slot)
    if len(set(selections.values())) < 4:
        st.warning('请选择四个不同的实验目录。')
        return
    if st.button('生成四 Baseline 联合分析', type='primary'):
        try:
            paths = {s: OUT/'runs'/selections[s]/'predictions.jsonl' for s in SLOTS}
            result = analyze(paths)
            target = export(result, OUT/'four_baseline_analysis')
            st.session_state['four_baseline_result'] = result
            st.success(f'分析完成：有效配对 {result["audit"]["paired_valid"]} 张；文件已导出到 {target}')
        except Exception as exc:
            st.error(str(exc))
    result = st.session_state.get('four_baseline_result')
    if not result:
        return
    with st.expander('研究人员：联合分析指标与抽样审计（请勿向盲标者展示）'):
        st.json(result['audit'])
        st.caption('四组指标基于同一共同有效样本；历史无哈希结果仅供描述性参考。')
        st.dataframe(result['scores'], use_container_width=True, hide_index=True)
        st.dataframe(result['transitions'], use_container_width=True, hide_index=True)
        st.download_button('下载含真实抽样类别的研究人员清单', to_csv(result['samples']), 'annotation_samples_RESEARCHER_ONLY.csv')
    st.divider()
    st.markdown('### 第一阶段：图片级独立盲标')
    st.info('填写顺序：①看图片 → ②选 Human/AI/无法判断 → ③给出置信度 → ④写判断理由 → ⑤保存。没有异常也可以保存。')
    reviewer = st.text_input('标注者代号（两位组员使用不同代号）', placeholder='例如 A01 / A02').strip()
    if not reviewer:
        st.warning('请先输入你的标注者代号。')
        return
    tasks = task_manifest(result['samples'])
    choices = {r['task_id']:r for r in tasks}
    completed = {r['task_id'] for r in records('image_labels') if r['reviewer'] == reviewer and r.get('status') == 'completed'}
    st.progress(len(completed.intersection(choices)) / len(choices))
    st.caption(f'你的完成进度：{len(completed.intersection(choices))}/{len(choices)} 张')
    # Keep navigation state separate from widget state. Streamlit can remove a
    # widget's key when a conditional branch temporarily hides the widget.
    selector_key = 'annotation_current_task'
    persistent_key = 'annotation_active_task_persistent'
    task_ids = list(choices)
    remembered = st.session_state.get(persistent_key)
    if remembered not in choices:
        remembered = task_ids[0]
        st.session_state[persistent_key] = remembered
    # Set widget state only before its creation; persistent state is authoritative.
    if st.session_state.get(selector_key) != remembered:
        st.session_state[selector_key] = remembered
    task = st.selectbox(
        '待标注图片', task_ids, key=selector_key,
        on_change=_remember_selected_task,
        format_func=lambda x: f'{x} · {"已完成" if x in completed else "待标注"}',
    )
    active_task = task
    st.session_state[persistent_key] = active_task
    notice = st.session_state.pop('annotation_notice', None)
    if notice:
        (st.success if notice[0] == 'success' else st.error)(notice[1])
    item = choices[active_task]
    path = resolve_image(item['image_path'])
    if path:
        st.image(str(path), use_container_width=True)
    else:
        st.error('图片文件不存在，当前任务不能盲标。请在运行电脑上配置 ARCHDIAGRAM_IMAGE_ROOT 指向数据集根目录，或修正 image_path。')
        return
    previous = image_label(active_task, reviewer)
    if previous:
        st.success('这张图片已保存过图片级盲标，可以继续添加视觉证据。')
    with st.form(f'image_label_form_{active_task}_{reviewer}'):
        image_prefix = f'image_{active_task}_{reviewer}_'
        guess = st.radio('1. 你认为这张图来自哪里？', ['Unsure','Human','AI'],
                         index=['Unsure','Human','AI'].index(previous['human_prediction']) if previous else 0,
                         format_func=_label_name, help='根据图片独立判断，不知道就选 Unsure。', key=image_prefix+'guess')
        confidence = st.slider('2. 判断置信度（1=很不确定；5=非常确定）',1,5,
                               value=int(previous.get('confidence',3)) if previous else 3, key=image_prefix+'confidence')
        anomaly = st.radio('3. 是否观察到可描述的视觉异常？', ['uncertain','yes','no'],
                           index=['uncertain','yes','no'].index(previous.get('has_anomaly','uncertain')) if previous else 0,
                           format_func=lambda x:{'uncertain':'不确定','yes':'有','no':'没有'}[x], key=image_prefix+'anomaly')
        reason = st.text_area('4. 判断补充说明（可选，不用重复下方视觉证据）',
                              value=previous.get('overall_reason','') if previous else '',
                              placeholder='仅填写无法由单条视觉证据表达的整体判断、犹豫之处；没有可留空。', key=image_prefix+'reason')
        st.form_submit_button('保存图片级盲标', type='primary', on_click=_save_image_label, args=(active_task, reviewer))
    if not previous:
        st.info('请先保存上方图片级盲标，再填写下面的视觉证据。')
        return
    st.markdown('### 第二步：逐条记录视觉证据')
    st.caption('一条证据填一行，可以反复添加。此处填写具体观察和位置；上方补充说明无需重复这些内容。删除为物理删除，无法在应用内恢复。')
    evidence = [r for r in records('visual_evidence') if r['task_id']==active_task and r['reviewer']==reviewer and not r.get('deleted')]
    if evidence:
        st.caption(f'当前图片已有 {len(evidence)} 条视觉证据，可逐条删除。')
        for ev in evidence:
            c1, c2 = st.columns([5, 1])
            with c1:
                st.markdown(f"**{ev['evidence_id']} · {CATEGORIES.get(ev['category'], ev['category'])}** — {ev['observation']}")
                st.caption(f"位置：{ev.get('location','')} · 方向：{ev.get('supports','')}")
            with c2:
                st.button('删除', key=f"delete_evidence_{active_task}_{reviewer}_{ev['record_id']}",
                          type='secondary', on_click=_delete_evidence,
                          args=(ev['record_id'], active_task, reviewer))
    else:
        st.caption('当前图片还没有视觉证据。')
    with st.form(f'visual_evidence_form_{active_task}_{reviewer}',clear_on_submit=False):
        evidence_prefix = f'evidence_{active_task}_{reviewer}_'
        category = st.selectbox('1. 证据类别', list(CATEGORIES), format_func=lambda k:f'{k} · {CATEGORIES[k]}', key=evidence_prefix+'category')
        observation = st.text_area('2. 具体观察到什么？',placeholder='例如：右侧两个模块之间的箭头终点悬空，没有连接到模块边框。', key=evidence_prefix+'observation')
        location = st.text_input('3. 位置',placeholder='例如：右侧中部 / Encoder 与 Decoder 之间', key=evidence_prefix+'location')
        evidence_type = st.selectbox('4. 观察类型',['anomaly','regularity','uncertain'],
                                     format_func=lambda x:{'anomaly':'异常：存在可见问题','regularity':'正常：存在明确规范特征','uncertain':'不确定：可能存在问题'}[x], key=evidence_prefix+'type')
        strength = st.select_slider('5. 现象明显程度（不是 AI 概率）', options=[0,1,2,3], value=2,
                                    format_func=lambda x:{0:'0 不确定',1:'1 轻微',2:'2 明显',3:'3 非常明显'}[x], key=evidence_prefix+'strength')
        supports = st.selectbox('6. 这个现象支持哪种来源？',['uncertain','nondiagnostic','supports_ai','supports_human'],
                                format_func=lambda x:{'uncertain':'不确定','nondiagnostic':'无法区分 AI/Human','supports_ai':'倾向支持 AI','supports_human':'倾向支持 Human'}[x], key=evidence_prefix+'supports')
        notes = st.text_input('7. 补充说明（可选）',placeholder='例如：人工绘图也可能出现此类错误', key=evidence_prefix+'notes')
        st.form_submit_button('添加一条视觉证据', on_click=_add_evidence, args=(active_task, reviewer))
    st.divider()
    st.markdown('### 第二阶段：模型 Reasoning 核查')
    st.warning('只有完成独立盲标后才应展开本阶段。建议在所有盲标任务完成并锁定后，由研究人员统一开展核查。')
    unlocked = st.checkbox('我确认本轮图片盲标已经完成，允许查看模型预测和 Reasoning', value=False, key=f'reasoning_unlock_{active_task}_{reviewer}')
    if unlocked:
        full = next(r for r in result['paired'] if r['image_id']==item['image_id'])
        slot = st.selectbox('核查哪个 Baseline？', SLOTS, format_func=lambda x:SLOT_NAMES[x])
        st.write('模型预测：', 'AI' if full[slot+'_prediction']==1 else 'Human')
        st.write('模型解释：', full[slot+'_reasoning'])
        prefix = f'reasoning_{active_task}_{reviewer}_{slot}_'
        with st.form(f'reasoning_review_form_{active_task}_{reviewer}_{slot}', clear_on_submit=False):
            st.text_area('模型声称的某一条证据（一次只核查一条）',
                         placeholder='请复制模型 Reasoning 中的一条英文证据陈述', key=prefix + 'claim')
            st.selectbox('证据类别', list(CATEGORIES), format_func=lambda x: CATEGORIES[x], key=prefix + 'category')
            st.selectbox('能否从图片/允许的上下文核实？', ['uncertain','yes','no'], key=prefix + 'verifiable')
            st.selectbox('该陈述是否被实际图像支持？', ['uncertain','yes','partial','no'], key=prefix + 'supported')
            st.selectbox('是否具有 AI/Human 区分价值？', ['uncertain','high','medium','low','none'], key=prefix + 'discriminative')
            st.selectbox('主要问题', ['none','unsupported_claim','ignored_anomaly','visual_style_bias',
                                  'scientific_plausibility_bias','attribution_conflict','insufficient_evidence'],
                         key=prefix + 'error_type')
            st.text_area('核查说明', key=prefix + 'note')
            st.form_submit_button('保存这一条 Reasoning 核查', type='primary',
                                  on_click=_save_reasoning_review, args=(active_task, reviewer, slot))
        notice = st.session_state.get('reasoning_notice')
        if notice and notice[1] == active_task and notice[2] == slot:
            (st.success if notice[0] == 'success' else st.error)(notice[3])
        saved_reviews = [r for r in records('reasoning_reviews')
                         if r.get('task_id') == active_task and r.get('reviewer') == reviewer
                         and r.get('baseline') == slot and not r.get('deleted')]
        st.markdown(f'**当前图片 · 当前 Baseline：已保存 {len(saved_reviews)} 条 Reasoning 核查**')
        if saved_reviews:
            for i, r in enumerate(reversed(saved_reviews), 1):
                with st.expander(f'{i}. {r.get("claim_id", "")} · {r.get("error_type", "none")} · {r.get("updated_at", "")}',
                                 expanded=(i == 1)):
                    st.write('模型证据：', r.get('model_claim', ''))
                    st.write('图像支持情况：', r.get('supported_by_image', ''))
                    st.write('区分价值：', r.get('discriminative_value', ''))
                    st.write('人工核查说明：', r.get('notes', ''))
        else:
            st.info('当前图片和 Baseline 暂无已保存核查。')
    with st.expander('研究人员：标注导出与一致性统计'):
        st.download_button('下载三张标注表 + 裁决表（CSV ZIP）',export_zip(),
                           'annotation_tables.zip','application/zip')
        stats = agreement(records('image_labels'))
        st.write('双人有效配对：',stats['paired_n'])
        st.write('原始一致率：',stats['agreement'] if stats['agreement'] is not None else '暂无')
        st.write("Cohen's κ：",stats['kappa'] if stats['kappa'] is not None else '暂无')
        st.caption('一致性统计只包含恰好两位标注者均给出 Human/AI 的图片；Unsure 单独分析。')
