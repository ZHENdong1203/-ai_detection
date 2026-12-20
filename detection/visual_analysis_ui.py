"""Local-only image analysis and dataset feature exploration."""
import io
import pandas as pd
import streamlit as st
from .visual_preprocess import analyze, VERSION
from .benchmark import build_a, load_b

FEATURES=['white_speck_density','bright_patch_ratio','lab_residual_mean','lab_residual_p95','high_frequency_energy','local_texture_variance','abnormal_region_ratio','affected_region_ratio','valid_fill_coverage']

def render_visual_analysis():
    import plotly.express as px
    st.header('OpenCV Visual Analysis · '+VERSION)
    st.caption('本地分析，不调用模型。候选异常并非 AI 来源证明；区域为连通填充候选，不等同于语义模块。')
    threshold=st.slider('颜色异常阈值（Lab）',2.0,15.0,5.0,.5)
    single,batch=st.tabs(['单图诊断','数据集特征分析'])
    with single:
        f=st.file_uploader('上传原始图片',type=['png','jpg','jpeg','webp'])
        if f:
            try:
                result,images=analyze(io.BytesIO(f.getvalue()),details=True,threshold=threshold)
                cols=st.columns(2)
                for i,(name,img) in enumerate(images.items()):cols[i%2].image(img,caption=name,use_container_width=True)
                st.json({k:v for k,v in result.items() if k!='regions'})
                st.dataframe(pd.DataFrame(result['regions']))
                if result['regions']:
                    region=st.selectbox('选择候选填充区域',range(len(result['regions'])))
                    x,y,w,h=result['regions'][region]['box']; st.image(images['原图'][y:y+h,x:x+w],caption='区域原图'); st.json(result['regions'][region])
            except Exception as e:st.exception(e)
    with batch:
        dataset=st.radio('数据集',['A','B'],horizontal=True)
        proxy=st.checkbox('A：允许未验证的人工代理标签',value=False)
        limit=st.number_input('最多图片数（0 为全部）',min_value=0,value=0)
        if st.button('批量提取视觉特征'):
            try:
                samples=build_a(proxy)[0] if dataset=='A' else load_b()
                if limit:samples=samples[:int(limit)]
                rows=[]; errors=[]; p=st.progress(0.)
                for i,s in enumerate(samples):
                    try:
                        r=analyze(s['image_path'],threshold=threshold); rows.append({**{k:s.get(k) for k in ('image_id','paper_id','label','label_basis','generator','mode')},**{k:r.get(k) for k in FEATURES},'version':VERSION,'threshold':threshold})
                    except Exception as e:errors.append({'image_id':s['image_id'],'error':str(e)})
                    p.progress((i+1)/len(samples))
                st.session_state['visual_batch']=(rows,errors,dataset,threshold)
            except Exception as e:st.exception(e)
        if 'visual_batch' in st.session_state:
            rows,errors,ds,t=st.session_state['visual_batch']; st.caption(f'结果：Dataset {ds} / 阈值 {t} / 成功 {len(rows)} / 失败 {len(errors)}')
            if errors:st.dataframe(errors)
            if rows:
                df=pd.DataFrame(rows); df['source']=df.label.map({0:'Human',1:'AI'}); feature=st.selectbox('特征',FEATURES)
                valid=df.dropna(subset=[feature]); st.plotly_chart(px.violin(valid,x='source',y=feature,color='source',box=True,points='all'),use_container_width=True)
                st.plotly_chart(px.histogram(valid,x=feature,color='source',barmode='overlay',opacity=.6),use_container_width=True)
                from sklearn.metrics import roc_auc_score,roc_curve
                if valid.label.nunique()==2:
                    auc=roc_auc_score(valid.label,valid[feature]); st.metric('单特征 AUROC（高值预测 AI）',f'{auc:.3f}'); fpr,tpr,_=roc_curve(valid.label,valid[feature]); st.plotly_chart(px.line(x=fpr,y=tpr,labels={'x':'FPR','y':'TPR'}),use_container_width=True)
                st.download_button('导出特征 CSV',df.to_csv(index=False).encode('utf-8-sig'),'visual_features.csv','text/csv')
