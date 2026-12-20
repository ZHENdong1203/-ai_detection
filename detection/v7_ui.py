"""Streamlit V7 page integrated into the existing detection application."""
import json
from pathlib import Path
import tempfile
import pandas as pd
import streamlit as st
from .benchmark import OUT
from . import v7

LABELS={'baseline':'Baseline','v6':'V6 五角色','score_calibration':'仅 VLM 校准',
        'tool_only':'仅视觉工具','v7_fusion':'V7 量化融合'}

def _folders(method):
    result={}
    for file in sorted((OUT/'runs').glob('*/config.json')):
        try:
            conf=v7.load_json(file)
            if conf.get('method')==method and conf.get('input_mode')=='image_only' and (file.parent/'predictions.jsonl').exists():
                result[file.parent.name]=file.parent
        except (OSError,ValueError):continue
    return result

def _select(method,key):
    dirs=_folders(method)
    if not dirs:
        st.warning('未找到对应实验，请将完整运行目录放在 data/detection/runs 下，或指定路径。')
    names=['手动输入目录']+list(dirs)
    choice=st.selectbox('选择 '+('Baseline' if method=='baseline' else 'V6 Agent')+' 实验',names,index=1 if dirs else 0,key=key)
    if choice=='手动输入目录':
        p=st.text_input('实验目录（含 config.json 与 predictions.jsonl）',key=key+'_path')
        return Path(p) if p.strip() else None
    return dirs[choice]

def _out(key):
    val=st.text_input('输出实验名（建议每种方案新建名称）',value='v7_'+key,key='v7_out_'+key)
    if not val or not all(c.isalnum() or c in '_-' for c in val):
        st.error('实验名只允许字母、数字、_、-')
        return None
    return OUT/'v7_experiments'/val

def _report(folder):
    rep=v7.load_json(Path(folder)/'report.json')
    st.caption(f"样本数 {rep['n']} · 独立来源组 {rep['paper_groups']} · {rep['schema']} · {rep['hash_verification']}")
    if rep['evaluation_mode']=='development_oof':
        st.warning('这是 Dataset A 开发探索 OOF，而非独立测试结果。不能直接声称 V7 已经证实泛化提升。')
    else:
        st.info('Dataset B 冻结模型结果；来源隔离已检查，仍需作者确认未用 B 调参和标签可靠性。')
    m=rep['metrics']; b=m['baseline'];f=m['v7_fusion']
    cols=st.columns(4)
    for col,key,label in zip(cols,('accuracy','macro_f1','ai_recall','human_fpr'),('Accuracy','Macro F1','AI Recall','Human FPR')):
        col.metric(label,f'{f[key]:.2%}',f'{(f[key]-b[key])*100:+.2f}pp',delta_color='inverse' if key=='human_fpr' else 'normal')
    display=pd.DataFrame([{'方法':LABELS[name], **{k:values.get(k) for k in ('accuracy','macro_f1','auroc','ai_recall','human_recall','human_fpr','coverage')}} for name,values in m.items()]).set_index('方法')
    st.bar_chart(display[['accuracy','macro_f1','ai_recall','human_fpr']])
    st.dataframe(display.style.format('{:.2%}',na_rep='N/A'),use_container_width=True)
    st.subheader('配对统计（同一批图片）')
    comp=rep['paired_vs_baseline']
    st.dataframe(pd.DataFrame([{'方法':LABELS[name],'纠正':x['fixed'],'退化':x['regressed'],
         'Accuracy Δ':x['accuracy_delta'],'McNemar p（逐图）':x['mcnemar_exact_image_level_p'],
         '论文簇 Bootstrap 95% CI':str(x['paper_cluster_bootstrap_ci95'])} for name,x in comp.items()]),use_container_width=True)
    st.caption('逐图 McNemar 忽略同论文样本相关性；论文/来源分组 Bootstrap 区间同样仅对当前预测有效。')
    st.write('V7 vs 仅 VLM 校准（增量贡献）',rep['paired_v7_vs_calibration'])
    st.write('V7 vs 仅视觉工具',rep['paired_v7_vs_tool_only'])
    st.write('标签来源审计',rep['label_basis'])
    st.write('混淆矩阵计数',pd.DataFrame([{ '方法':LABELS[n], **{k:m[n][k] for k in ('tp','tn','fp','fn','valid','n')}} for n in m]))
    with st.expander('分生成器 AI Recall'):
        st.dataframe(pd.DataFrame([{'方法':LABELS[n],'分组':k,**val} for n,x in m.items() for k,val in x['ai_groups'].items()]),use_container_width=True)
    with st.expander('完整实验审计 / 五折划分'):
        st.json(rep)
    for file in ('report.json','metrics.csv','paired_predictions.csv','frozen_model.json','bundle.json'):
        p=Path(folder)/file
        if p.exists():st.download_button('下载 '+file,p.read_bytes(),file,key='v7_download_'+file+str(folder))

def render():
    st.header('V7 证据融合 · Image Only')
    st.caption('一次同配置 VLM 判断 + 本地量化工具 + 固定 Logistic Regression；保留 V6 与消融对照。')
    st.info('推荐先执行「历史日志复用」验证已保存的 160 张图，无需 API、无需原图。正式验证需使用实际图片和独立 Dataset B。')
    tab=st.radio('V7 实验流程',['历史日志复用（0 API）','实际图片特征采集','独立测试（Dataset B）','单图推理','历史报告'],horizontal=True,key='v7_mode')
    try:
        if tab=='历史日志复用（0 API）':
            b=_select('baseline','v7_replay_baseline'); a=_select('multi_agent','v7_replay_v6')
            verify=st.checkbox('同时验证原始图片 SHA256 及冻结清单（原始文件在本机时启用）',value=False)
            out=_out('replay')
            if st.button('一键运行 V7 + 三组消融',type='primary',disabled=not (b and a and out)):
                with st.spinner('正在配对、五折训练及生成报告...'):
                    bundle=v7.replay(b,a,verify);v7.run_development(bundle,out)
                st.session_state['v7_last']=str(out);st.success('开发 OOF 完成：'+str(out))
        elif tab=='实际图片特征采集':
            b=_select('baseline','v7_live_baseline')
            schema=st.selectbox('量化工具方案',v7.SCHEMAS,
                      format_func=lambda x:'原始分辨率（已验证的 V7 方案）' if x==v7.NATIVE else '统一 768×768 + 边缘/频域/局部分析（新增敏感性实验）')
            st.caption('先通过原 Benchmark 页面在当前冻结样本集运行 Image Only Baseline。V7 不再次调用 VLM，只读取同模型历史分数并计算量化工具。归一化方案仅控制工具侧，Baseline 仍使用原图。')
            out=_out('collect')
            if st.button('采集 / 续跑并自动处理',type='primary',disabled=not(b and out)):
                bar=st.progress(0)
                bundle=v7.collect(b,schema,lambda i,n:bar.progress(i/n),cache_dir=out)
                v7.write_json(out/'bundle.json',bundle,immutable=True)
                if bundle['rows'][0]['dataset']=='A':
                    v7.run_development(bundle,out);st.session_state['v7_last']=str(out)
                    st.success('A 开发 OOF、冻结模型已保存')
                else:st.success('B 特征采集完成。前往独立测试，使用 A 冻结模型。')
        elif tab=='独立测试（Dataset B）':
            st.warning('仅允许 Dataset B，禁止重新拟合、阈值搜索或选模型。A/B 的内容哈希、Image ID、论文及候选图来源不得重叠。')
            bundle=st.text_input('B 的 bundle.json 路径',key='v7_test_bundle')
            model=st.text_input('A 的 frozen_model.json 路径',key='v7_test_model')
            out=_out('test')
            if st.button('执行冻结模型独立测试',disabled=not(bundle and model and out),type='primary'):
                v7.run_test(v7.load_json(bundle),v7.load_json(model),out)
                st.session_state['v7_last']=str(out);st.success('完成独立测试')
        elif tab=='单图推理':
            model=st.text_input('frozen_model.json 路径',key='v7_predict_model')
            pic=st.file_uploader('上传架构图',type=['png','jpg','jpeg','webp'])
            if pic:st.image(pic.getvalue(),width=400)
            if st.button('执行 V7 单图预测（1 次 VLM，可重试）',type='primary',disabled=not(model and pic)):
                with tempfile.TemporaryDirectory() as d:
                    path=Path(d)/('input'+Path(pic.name).suffix);path.write_bytes(pic.getvalue())
                    with st.spinner('调用 VLM、提取视觉证据及融合...'):
                        result=v7.predict_image(path,v7.load_json(model))
                st.session_state['v7_prediction']=result
            if 'v7_prediction' in st.session_state:
                r=st.session_state['v7_prediction'];st.metric('V7 预测','AI' if r['prediction'] else 'Human')
                st.metric('AI Score',f"{r['ai_score']:.3f}");st.write('Baseline reasoning',r['baseline_reasoning'])
                st.dataframe(pd.DataFrame(r['evidence_contributions']),use_container_width=True)
                st.download_button('下载推理 JSON',json.dumps(r,ensure_ascii=False,indent=2),'v7_prediction.json')
        else:
            root=OUT/'v7_experiments'
            paths=sorted(p.parent for p in root.glob('*/report.json'))
            # The package includes reproducible development reports; no raw images.
            paths += sorted(p.parent for p in (Path(__file__).resolve().parents[1]/'reports').glob('*/report.json'))
            folder=st.selectbox('报告目录',['手动输入']+[str(p) for p in paths])
            if folder=='手动输入':folder=st.text_input('报告所在目录',key='v7_report_dir')
            if folder:st.session_state['v7_last']=folder
        last=st.session_state.get('v7_last')
        if last and (Path(last)/'report.json').is_file() and tab!='单图推理':
            st.divider();_report(last)
    except Exception as exc:st.error(str(exc))
