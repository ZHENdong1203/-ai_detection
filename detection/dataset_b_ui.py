"""Independent external test page, separate from all fixed A results."""
from pathlib import Path
import pandas as pd
import streamlit as st
from . import dataset_b as b, dataset_b_test as test

def render():
    st.header('Dataset B 独立测试')
    st.caption('专家参考标签仅用于事后计算指标；推理加载 Dataset A 冻结模型，不在 B 上训练、调参或更新人工证据。')
    st.info('目标：是否疑似 AI 生成或编辑（专家参考标签），不是经真实绘制过程核实的来源。')
    try:
        manifest=b.load_manifest()
    except (OSError,ValueError,KeyError) as exc:
        st.warning(f'未能读取 data/dataset_b/labels.jsonl：{exc}')
        manifest=[]
    if manifest:
        c=st.columns(4)
        c[0].metric('测试图片',len(manifest))
        c[1].metric('疑似 AI',sum(r['label']==1 for r in manifest))
        c[2].metric('未怀疑 AI',sum(r['label']==0 for r in manifest))
        c[3].metric('来源论文',len({r['paper_id'] for r in manifest}))
        st.caption('包含全部300张有是/否参考标签的图片，其中1张置信度与视觉证据待补充；不自动剔除。')
        st.subheader('图片路径与模型选择')
        image_dir=st.text_input('图片目录（300张原始候选图，可直接选择现有文件夹路径）',
                                str(b.B_DIR/'images'),key='dataset_b_image_dir')
        _,missing=b.resolve_images(manifest,image_dir)
        st.metric('图片文件存在',f'{len(manifest)-len(missing)}/{len(manifest)}')
        if missing:
            st.warning('尚缺图片文件。请设置原候选图目录，或者把对应 PNG 放入上述目录，保持原文件名。')
            with st.expander('缺失图片文件名（可下载）'):
                st.dataframe(pd.DataFrame({'缺失文件':missing}),hide_index=True,width='stretch')
                st.download_button('下载缺失清单',pd.DataFrame({'缺失文件':missing}).to_csv(index=False).encode('utf-8-sig'),'dataset_b_missing.csv','text/csv')
        options=test.model_options()
        if not options:
            st.warning('尚未找到 Dataset A 的 V8.1/V8.2 冻结模型。请先完成 A 的 Agent 实验，保留 data/detection/v81_agent_runs 或 v82_agent_runs。')
        else:
            def fmt(k):
                m=options[k];c=m['baseline']
                tag=' · Empirical Profile' if m.get('external_empirical') else ' · Rubric-only' if m.get('profile',{}).get('mode')=='rubric_only' else ''
                return f'{m["version"]}{tag} · {c["model"]} · {c["input_mode"]} · {Path(k).parent.name}' 
            choice=st.selectbox('已冻结的 Dataset A 模型（先验选定，不根据 B 表现选模型）',list(options),format_func=fmt,key='dataset_b_model')
            option=options[choice]
            variant=st.selectbox('已冻结的 Agent 配置',option['variants'],format_func=lambda k:'Full' if k=='full' else '关闭人工证据',key='dataset_b_variant')
            base=option['baseline']
            profile=option.get('profile',{})
            if option['version']=='V8.2':
                st.caption(f"实际人工证据模式：{profile.get('mode') or '未知'} · 独立来源 {profile.get('source_count')} 张 · 优先维度 {', '.join(profile.get('focused_dimensions') or []) or '无'}")
            st.caption(f'模型：{base["model"]} · 输入：{base["input_mode"]} · 自动输出 Direct VLM、V7 Anchor 与所选 Agent。')
            if base['input_mode']=='context_aware':
                st.warning('此模式使用清单中原始候选图附带的 caption/method_context；请确认与 A 的输入协议相符后再运行。仅图像模式需选择已冻结的 image_only 模型。')
            ack=st.checkbox('确认此模型与配置已在 Dataset A 上确定，Dataset B 不用于选模或调参。',key='dataset_b_ack')
            if st.button('开始 / 继续独立测试',disabled=bool(missing) or not ack,type='primary',key='dataset_b_start'):
                bar=st.progress(0);status=st.empty()
                try:
                    status.caption('校验全部图片并冻结完整300张样本集…')
                    samples=b.freeze_all(manifest,image_dir)
                    name,result=test.run_test(samples,option,variant,lambda i,n:bar.progress(i/n),lambda msg:status.caption(str(msg)))
                    if result.get(variant) and len(result[variant][0])==len(samples):
                        st.success('独立测试完成：'+name);st.session_state['dataset_b_preferred']=(option['version'],name)
                    else:
                        st.warning('运行未完成，保留缓存。使用相同模型和图片路径点击继续。')
                        failures=result.get(variant,([],{},None))[1].get('execution',{}).get('failures',[])
                        if failures:
                            st.dataframe(pd.DataFrame(failures),hide_index=True,width='stretch')
                except Exception as exc:
                    st.error(str(exc))
            if option['version']=='V8.2' and not option.get('external_empirical') and 'full' in option['variants']:
                with st.expander('新增：实证人工证据 Profile（独立开发拟合）'):
                    st.write('使用 A01/A02 的开发标注构建与 B 来源隔离的 Profile，在原冻结 A 样本上重新拟合 Full；不发布 A 的评测指标，不读取 B 参考标签进行拟合。完成后在上方选择新的 Empirical Profile 模型进行 B 测试。')
                    st.warning('保留当前及历史实验不变。此步骤可能新增 A 的 Planner/Review API 调用；B 测试另行运行。如果已依据 B 表现修改方案，应将新结果视为探索性。')
                    emp_ack=st.checkbox('确认仅使用 A 开发数据拟合，不依据 B 的结果筛选证据或参数',key='dataset_b_emp_ack')
                    if st.button('构建 / 继续实证 Profile 模型',disabled=bool(missing) or not emp_ack,key='dataset_b_emp_fit'):
                        from .external_empirical import prepare_model
                        bar2=st.progress(0);msg=st.empty()
                        try:
                            samples=b.freeze_all(manifest,image_dir)
                            name,path=prepare_model(option,samples,lambda i,n:bar2.progress(i/n),lambda m:msg.caption(str(m)))
                            if path:st.success('冻结完成：'+name+'。刷新页面，在模型列表选择 Empirical Profile。')
                            else:st.warning('开发拟合尚未完成，保留断点。使用相同父模型和图片目录继续。')
                        except Exception as exc:st.error(str(exc))
    st.divider()
    st.subheader('Dataset B 历史结果')
    groups=test.result_groups()
    if not groups:
        st.info('暂无已完整发布的 Dataset B 结果。')
        return
    keys=list(groups)
    preferred=st.session_state.get('dataset_b_preferred')
    selection=st.selectbox('查看已发布的独立测试',keys,index=keys.index(preferred) if preferred in keys else 0,
                           format_func=lambda k:' · '.join(k),key='dataset_b_result')
    group=groups[selection]
    conf=group['config']['baseline']
    st.caption(f'{conf["model"]} · {conf["input_mode"]} · 固定测试分母 {len(group["samples"])} 张；'
               'Accuracy、Macro F1、Recall 按完整样本计算，AUROC 与 Precision 按有效预测计算。')
    profile=group['config'].get('human_evidence_profile') or {}
    if profile:
        st.caption(f"历史实际人工证据：{profile.get('mode')} · 来源 {profile.get('source_count')} 张 · 优先维度 {', '.join(profile.get('focused_dimensions') or []) or '无'}")
    if group['config'].get('external_empirical'):
        st.info('实证 Profile 外部实验：以预先固定的 A 开发知识及 B 来源运行；若 B 结果参与过方案选择，仅作探索性解释。')
    rows,details,pairs=test.summarize(group)
    df=pd.DataFrame(rows)
    metric_cols=['Coverage','Accuracy','Macro F1','Balanced Accuracy','AI Recall','AI Precision（有效）','Human FPR','AUROC（有效）']
    st.dataframe(df,hide_index=True,width='stretch',column_config={k:st.column_config.NumberColumn(format='percent') for k in metric_cols})
    st.bar_chart(df.set_index('方法')[['Accuracy','Macro F1','AI Recall','AUROC（有效）']])
    variant=st.selectbox('查看混淆矩阵',list(details),key='dataset_b_confusion')
    d=details[variant]['overall']
    matrix=pd.DataFrame([[d['tn'],d['fp']],[d['fn'],d['tp']]],index=['参考否','参考是'],columns=['预测Human','预测AI'])
    import plotly.graph_objects as go
    fig=go.Figure(go.Heatmap(z=matrix.values,x=list(matrix.columns),y=list(matrix.index),
                             text=matrix.values,texttemplate='%{text}',colorscale='Blues'))
    fig.update_layout(height=350,title='混淆矩阵（有效预测）')
    fig.update_yaxes(autorange='reversed')
    st.plotly_chart(fig,width='stretch',config={'displaylogo':False,'toImageButtonOptions':{'format':'svg'}})
    if pairs:
        st.caption('共同有效样本的与 Direct VLM 配对结果；不补算缺失预测。')
        st.dataframe(pd.DataFrame(pairs),hide_index=True,width='stretch')
    comparison=test.empirical_parent_comparison(group,groups)
    if comparison:
        st.subheader('实证 Profile 与预先指定父模型对照')
        st.caption('固定同一 B 样本；不依据表现选取对照。指标均以人工参考标签为基准。')
        st.dataframe(pd.DataFrame(comparison['rows']),hide_index=True,width='stretch',column_config={k:st.column_config.NumberColumn(format='percent') for k in metric_cols})
        st.caption(f"共同有效 {comparison['common']} · 纠正 {comparison['fixed']} · 新增误判 {comparison['regressed']} · McNemar p（探索性） {comparison['mcnemar_p']}")
        if not comparison['same_direct_predictions']:st.warning('实证实验未确认复用父模型的同一 Direct VLM 预测；差异可能包含初始推理波动。')
    st.download_button('下载指标 CSV',df.to_csv(index=False).encode('utf-8-sig'),'dataset_b_metrics.csv','text/csv')
    if pairs:
        st.download_button('下载配对比较 CSV',pd.DataFrame(pairs).to_csv(index=False).encode('utf-8-sig'),'dataset_b_paired.csv','text/csv')
    predfile=group['results'][variant]['folder']/'predictions.jsonl'
    st.download_button('下载所选方法逐图预测 JSONL',predfile.read_bytes(),'dataset_b_'+variant+'_predictions.jsonl','application/jsonl')
