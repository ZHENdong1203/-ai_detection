"""Streamlit UI for the Qwen single-model baseline."""
import json
import os
from pathlib import Path
import pandas as pd
import streamlit as st
from dotenv import dotenv_values
import pipeline as core
import evaluation as ev


def render(provider="qwen"):
    gpt=provider=='gpt'
    name='GPT' if gpt else 'Qwen'
    st.subheader(f'{name} 单模型 · Human / AI 图像判别')
    st.caption('零样本、单次视觉分类。仅输入图片；两种模型使用相同提示词、预处理和统计方法。')
    config=dotenv_values(core.ROOT/'.env',encoding='utf-8-sig')
    prefix='GPT_EVAL' if gpt else 'QWEN'
    def setting(suffix,default=''):
        return config.get(prefix+'_'+suffix) or os.getenv(prefix+'_'+suffix) or default
    model=st.text_input('视觉模型名称',value=setting('MODEL','gpt-4.1' if gpt else 'qwen3-vl-plus'),key=prefix+'_model')
    url=st.text_input('OpenAI 兼容接口地址',value=setting('BASE_URL','https://api.openai.com/v1' if gpt else ''),key=prefix+'_url')
    key=setting('API_KEY')
    if not key:
        key=(config.get('OPENAI_API_KEY') or os.getenv('OPENAI_API_KEY')) if gpt else (config.get('DASHSCOPE_API_KEY') or os.getenv('DASHSCOPE_API_KEY'))
    st.caption('GPT 使用 GPT_EVAL_API_KEY（未配置时使用 OPENAI_API_KEY）；Qwen 使用 QWEN_API_KEY 或 DASHSCOPE_API_KEY。请选择支持图片输入的模型。')
    samples=ev.dataset()
    h=sum(s['label']=='human' for s in samples)
    st.write(f'当前审核通过数据：Human {h} 张 · AI {len(samples)-h} 张')
    per_class=st.number_input('每类评估数量（0 表示全部；试运行可填 2）',min_value=0,max_value=100000,value=0)
    st.warning('Human/AI 对应不同年份且 AI 为参考原图重绘，结果可能受绘图风格、年份和分辨率影响，不能单凭准确率证明识别了 AI 来源。置信度是模型自报值。')
    with st.expander('固定评估提示词与处理方式'):
        st.code(ev.PROMPT)
        st.write('两类图片统一转 RGB PNG、去除元数据、最长边不超过 1536，不放大。temperature=0，固定顺序种子 42；不训练模型。')
    if st.button('创建评估快照',disabled=not samples or not model.strip() or not url.strip()):
        try:
            folder=ev.create_run(model.strip(),url.strip(),per_class=per_class,provider=provider)
            st.session_state[prefix+'_run']=folder.name
            st.success('已创建固定快照。点击下方运行按钮才会调用模型。')
        except Exception as error:st.error(str(error))
    root=core.DATA/'evaluations'
    folders=sorted([p for p in root.iterdir() if (p/'run.json').exists()],reverse=True) if root.exists() else []
    folders=[p for p in folders if json.loads((p/'run.json').read_text(encoding='utf-8')).get('provider','qwen')==provider]
    if not folders:
        st.info('请先创建评估快照。');return
    names=[p.name for p in folders]
    selected=st.selectbox('评估记录',names,index=names.index(st.session_state[prefix+'_run']) if st.session_state.get(prefix+'_run') in names else 0)
    folder=root/selected
    run=json.loads((folder/'run.json').read_text(encoding='utf-8'))
    st.write('本次固定模型：',run['model'],'· 图片数：',len(run['samples']))
    st.caption('本次模型与接口以快照为准；修改上方配置后需新建快照。运行会调用付费接口；已记录的样本不重复调用，失败样本也不会自动重试。')
    if st.button('运行 / 继续评估',type='primary',disabled=not key):
        progress=st.progress(0,text='开始评估')
        try:
            ev.execute(folder,key,lambda n,total:progress.progress(n/total,text=f'已处理 {n}/{total}'))
        except Exception as error:st.error(f'评估未完成：{type(error).__name__}，请检查配置。')
    if not key:st.info(f'请在 .env 填写 {prefix}_API_KEY 后运行。')
    predictions=core.unique_rows(folder/'predictions.jsonl','sample_id')
    result=ev.metrics(run['samples'],predictions)
    cols=st.columns(5)
    for col,label,value in zip(cols,['准确率（有效回答）','Balanced accuracy','Macro-F1','覆盖率','调用 / 解析失败'],
                               [result['accuracy'],result['balanced_accuracy'],result['macro_f1'],result['coverage'],result['errors']]):
        col.metric(label,str(value) if label=='调用 / 解析失败' else f'{value:.1%}' if value is not None else '—')
    st.caption(f"有效回答 {result['valid']}/{result['total']}；未完成和失败不计入准确率，需同时报告覆盖率。")
    st.markdown('**混淆矩阵：行是真实标签，列是预测标签**')
    st.dataframe(pd.DataFrame(result['matrix']).T.rename_axis('真实标签'),use_container_width=True)
    st.dataframe(pd.DataFrame(result['per_class']).T.rename_axis('类别'),use_container_width=True)
    output=[]
    for sample in run['samples']:
        prediction=predictions.get(sample['sample_id'],{})
        output.append(dict(sample_id=sample['sample_id'],真实=sample['label'],预测=prediction.get('label',''),
                           状态=prediction.get('status','pending'),正确=prediction.get('label')==sample['label'] if prediction.get('status')=='ok' else None,
                           置信度=prediction.get('confidence'),理由=prediction.get('reason',''),错误=prediction.get('error',''),
                           venue=sample['venue'],year=sample['year'],paper_id=sample['paper_id']))
    frame=pd.DataFrame(output)
    st.markdown('**逐图结果与错误分析**')
    mode=st.radio('查看样本',['误判','全部','失败'],horizontal=True)
    visible=[r for r in output if mode=='全部' or (mode=='误判' and r['正确'] is False) or (mode=='失败' and r['状态']=='error')]
    st.dataframe(visible,use_container_width=True)
    if visible:
        sid=st.selectbox('查看样本详情',[r['sample_id'] for r in visible])
        sample=next(s for s in run['samples'] if s['sample_id']==sid)
        path=core.ROOT/sample['image_path']
        if path.exists():st.image(str(path),use_container_width=True)
        st.json(next(r for r in output if r['sample_id']==sid))
        with st.expander('模型原始输出'):st.code(predictions.get(sid,{}).get('raw','尚未处理'))
    if not frame.empty:
        st.markdown('**按会议 / 年份诊断（仅供观察混杂因素）**')
        valid=frame[frame['状态']=='ok']
        if not valid.empty:st.dataframe(valid.groupby(['venue','year','真实'])['正确'].agg(['count','mean']).rename(columns={'count':'有效样本','mean':'准确率'}))
    report=dict(config={k:v for k,v in run.items() if k!='samples'},metrics=result,samples=run['samples'],predictions=list(predictions.values()))
    st.download_button('下载完整评估 JSON',json.dumps(report,ensure_ascii=False,indent=2),provider+'_evaluation.json','application/json')
    st.download_button('下载逐图结果 CSV',frame.to_csv(index=False).encode('utf-8-sig'),provider+'_predictions.csv','text/csv')
