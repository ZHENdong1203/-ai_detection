"""Automatic annotation diagnostics and leakage-aware Evidence Profile generation."""
import json
import pandas as pd
import streamlit as st
from .benchmark import OUT
from .evidence_profile import build_profile, PROFILE_DIR
from .annotation_evidence_stats import annotated_dataset, distribution, available_baselines, outcome_table


def render():
    st.header('人工证据分析与 Evidence Profile')
    st.caption('自动读取已有人工标注，不需要逐张选择。所有分析均为离线统计，不会将逐图人工标签传入 Agent。')
    try:
        matched,audit=annotated_dataset()
    except Exception as exc:
        st.error(f'读取人工标注失败：{exc}');return
    if audit.get('missing_dataset'):
        st.warning('尚未找到 data/detection/dataset_a_split.jsonl，请先在 Benchmark 页面构建 Dataset A。');return
    c1,c2,c3=st.columns(3)
    c1.metric('匹配的双人已标注图片',len(matched))
    c2.metric('Dataset A 总图片',audit['dataset_total'])
    c3.metric('已记录视觉证据的任务',audit['evidence_tasks'])
    if not matched:
        st.warning('没有匹配到标注。请检查 data/detection/annotation_v2 和 image_id 是否与当前 Dataset A 一致。');return
    from .agreement import analyze
    from .annotation_workflow import task_id
    st.caption(f"双人完成任务 {audit['common']}；单人任务 {audit['single']}（排除）；未匹配双人任务 {audit['common']-len(matched)}")
    st.subheader('标注一致性分析（A01 / A02）')
    pred, anomaly, dims, detail = analyze(task_id(str(r['image_id'])) for r in matched)
    def fmt(v): return 'N/A' if v is None else f'{v:.3f}'
    a,b,c,d=st.columns(4)
    a.metric('来源判断一致率',fmt(pred['agreement']))
    b.metric('来源 Cohen Kappa',fmt(pred['kappa']))
    c.metric('异常判断一致率',fmt(anomaly['agreement']))
    d.metric('异常 Cohen Kappa',fmt(anomaly['kappa']))
    st.caption(f"来源有效配对 {pred['n']}（Unsure 单独类别）；异常有效配对 {anomaly['n']}。维度统计仅比较双方均有证据记录的任务，未记录不等于确认无异常。")
    df=pd.DataFrame(detail)
    if not df.empty:
        st.dataframe(pd.crosstab(df['A01'],df['A02']),use_container_width=True)
        st.dataframe(pd.DataFrame(dims),hide_index=True,use_container_width=True)
        st.bar_chart(pd.DataFrame(dims).set_index('维度')[['agreement','Jaccard']])
        st.dataframe(df[df['A01']!=df['A02']],hide_index=True,use_container_width=True)
        st.download_button('下载双人一致性明细',df.to_csv(index=False).encode('utf-8-sig'),'agreement.csv','text/csv')
    st.info('以下分布使用全部已匹配的标注，仅用于描述性分析；样本是目的性抽样，不代表总体发生率。')
    try:dist,totals=distribution(matched)
    except Exception as exc:st.error(f'证据统计失败：{exc}');return
    st.subheader('① V1–V7 异常分布')
    st.caption(f'分母：AI {totals["AI"]} 张、Human {totals["Human"]} 张。每张图片在每个维度最多计数一次；只计明确标注为 anomaly 的证据。')
    st.dataframe(pd.DataFrame(dist),hide_index=True,use_container_width=True,
                 column_config={'AI异常比例':st.column_config.NumberColumn(format='%.3f',help='0–1 之间的小数比例'),
                                'Human异常比例':st.column_config.NumberColumn(format='%.3f')})
    chart=pd.DataFrame([{'维度':r['维度'],'AI':r['AI异常比例'],'Human':r['Human异常比例']} for r in dist]).set_index('维度')
    st.bar_chart(chart)
    st.download_button('下载异常分布 CSV',pd.DataFrame(dist).to_csv(index=False).encode('utf-8-sig'),'evidence_distribution.csv','text/csv')

    st.subheader('② 与 Baseline TP / FN / FP / TN 的关联')
    runs=available_baselines()
    if not runs:
        st.warning('未找到 Baseline 预测文件。请将结果放在 data/detection/runs/<run_name>/predictions.jsonl。')
    else:
        selected=st.selectbox('选择 Baseline 运行结果',runs)
        try:table,counts,issues,detail=outcome_table(matched,selected)
        except Exception as exc:st.error(f'关联失败：{exc}');table=[]
        if table:
            st.caption('各单元格是该混淆类别中出现该异常的去重图片数。注意 FN/FP 数量会受到该组样本总数影响。')
            st.write('匹配的混淆类别分母：'+' · '.join(f'{k} {counts[k]}' for k in ('TP','FN','FP','TN')))
            st.dataframe(pd.DataFrame(table),hide_index=True,use_container_width=True)
            rate_rows=[{'维度':r['维度'],**{k:r[k+'组内比例'] for k in ('TP','FN','FP','TN')}} for r in table]
            st.caption('下图为各混淆类别内部的异常占比，适合比较 FN 与 TP、FP 与 TN。')
            st.bar_chart(pd.DataFrame(rate_rows).set_index('维度'))
            if issues:st.warning('未纳入统计的图片：'+', '.join(f'{k} {v}' for k,v in issues.items()))
            st.download_button('下载 FN/FP 关联表',pd.DataFrame(table).to_csv(index=False).encode('utf-8-sig'),'evidence_baseline_association.csv','text/csv')
            with st.expander('查看逐图关联明细（仅供离线分析）'):
                st.dataframe(pd.DataFrame(detail),hide_index=True,use_container_width=True)
                st.download_button('下载逐图关联明细',pd.DataFrame(detail).to_csv(index=False).encode('utf-8-sig'),'evidence_image_detail.csv','text/csv')

    st.subheader('③ 自动生成 Evidence Profile')
    st.warning('只允许开发集参与 Profile 生成；已用于 Profile 的图片不得再作为独立测试样本。')
    dev=[r for r in matched if str(r.get('split','')).lower() in ('dev','development','train')]
    held_out=len(matched)-len(dev)
    st.write(f'自动筛选开发集：**{len(dev)}** 张；非开发集或划分不明：**{held_out}** 张（自动排除）。')
    from .heldout import run_samples, eligible
    root=OUT/'runs'
    refs={p.name:p for p in root.iterdir() if p.is_dir() and (p/'config.json').exists()} if root.exists() else {}
    selected=st.multiselect('排除已有实验的图片及同源论文',sorted(refs))
    if selected:
        try:
            targets=[r for name in selected for r in run_samples(refs[name])]
            before=len(dev);dev=eligible(dev,targets)
            st.write(f'过滤前 {before} 张；排除 {before-len(dev)} 张；剩余 {len(dev)} 张')
            if dev:
                dist,_=distribution(dev);st.dataframe(pd.DataFrame(dist),use_container_width=True)
        except Exception as exc:st.error(str(exc));dev=[]
    version=st.text_input('新 Profile 版本',value='human_evidence_v2_heldout' if selected else 'human_evidence_v1')
    if st.button('从开发集自动生成并冻结 Profile',type='primary',disabled=not dev):
        if not version or not all(c.isalnum() or c in ('_','-') for c in version):
            st.error('版本名只能包含字母、数字、下划线或短横线。')
        else:
            try:
                profile,target=build_profile([str(r['image_id']) for r in dev],version)
                st.success(f'已保存：{target}');st.json(profile)
            except Exception as exc:st.error(str(exc))
    profiles=sorted(PROFILE_DIR.glob('*.json')) if PROFILE_DIR.exists() else []
    if profiles:
        chosen=st.selectbox('查看已保存的 Profile',profiles,format_func=lambda p:p.stem)
        obj=json.loads(chosen.read_text(encoding='utf-8'))
        st.caption(f"开发样本 {obj.get('image_count',0)} 张；AI {obj.get('ai_count',0)} / Human {obj.get('human_count',0)}。")
        st.dataframe(pd.DataFrame([{'维度':k,'名称':v.get('name'),'AI异常数':v.get('ai_observed'),
          'Human异常数':v.get('human_observed'),'AI异常比例':v.get('ai_rate'),
          'Human异常比例':v.get('human_rate'),'负责Agent':v.get('agent')}
          for k,v in obj.get('dimensions',{}).items()]),hide_index=True,use_container_width=True)
        st.download_button('下载 Profile JSON',chosen.read_bytes(),chosen.name,'application/json')
