import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from .experiment import evaluate
from .paired_evaluation import mcnemar


def render_comparison(df,datasets,common,config_runs,chosen):
    cols=['Accuracy','AI Recall','Human FPR','Macro-F1','Balanced Accuracy'] if 'Accuracy' in df else ['AI Recall','Human FPR','Macro-F1','Balanced Accuracy']
    signatures={tuple(str(config_runs[n][1].get(k)) for k in ('model','provider','input_mode','prompt_version','evidence_profile_hash','image_ids','sample_set_id','threshold','prompt_hash','v7_schema','v7_bundle_sha256','v7_frozen_model_sha256','v8_schema','v8_bundle_sha256','v8_frozen_model_sha256')) for n in chosen}
    comparable=len(signatures)==1
    if not comparable or not all(config_runs[n][1].get('sample_set_id') for n in chosen):st.warning('实验配置或原始样本清单不同：仅作描述性比较，不可直接归因。')
    full=[n for n in chosen if config_runs[n][1].get('ablation')=='full']
    ref=st.selectbox('完整模型参照',full) if full else None
    if not ref:st.warning('请选择 full 实验作为消融参照。')
    frame=df.set_index('实验'); names=list(frame.index)
    tabs=st.tabs(['性能画像','模块贡献','错误迁移','成本效率','明细'])
    with tabs[0]:
        fig=go.Figure()
        axes=['AI Recall','Human specificity','Macro-F1','Balanced Accuracy']
        for n in names:
            r=frame.loc[n]; vals=[r['AI Recall'],1-r['Human FPR'],r['Macro-F1'],r['Balanced Accuracy']]
            fig.add_trace(go.Scatterpolar(r=vals+vals[:1],theta=axes+axes[:1],name=n,mode='lines+markers'))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0,1],tickformat='.0%')),height=500)
        st.plotly_chart(fig,use_container_width=True)
        z=frame[cols].to_numpy(dtype=float)*100
        fig=go.Figure(go.Heatmap(z=z,x=cols,y=names,colorscale='Blues',zmin=0,zmax=100,text=[[f'{v:.2f}%' for v in row] for row in z],texttemplate='%{text}'))
        st.caption('Human FPR 越低越好，其余指标越高越好。')
        st.plotly_chart(fig,use_container_width=True)
    with tabs[1]:
        if ref:
            delta=(frame.loc[ref,cols]-frame[cols])*100;delta['Human FPR']*=-1;delta=delta.drop(index=ref)
            fig=go.Figure(go.Heatmap(z=delta.to_numpy(dtype=float),x=cols,y=list(delta.index),colorscale='RdBu',zmid=0,text=[[f'{v:+.2f}' for v in row] for row in delta.to_numpy(dtype=float)],texttemplate='%{text}'))
            st.caption('正值表示完整模型更好，负值表示移除模块后表现更好；单位 pp。')
            st.plotly_chart(fig,use_container_width=True)
            for n,v in delta['Macro-F1'].dropna().sort_values(ascending=False).items():
                st.write(f'{n}：完整模型 Macro-F1 相对该配置 {v:+.2f} pp。')
            st.caption('以上为观察到的差异，不代表统计显著性或独立因果贡献。')
    with tabs[2]:
        if ref and len(names)>1:
            other=st.selectbox('错误迁移对照',[n for n in names if n!=ref]); counts=[0]*4
            for i in common:
                a=datasets[other][i];b=datasets[ref][i]; counts[2*int(a['prediction']!=a['label'])+int(b['prediction']!=b['label'])]+=1
            fig=go.Figure(go.Sankey(node=dict(label=['消融正确','消融错误','Full 正确','Full 错误']),link=dict(source=[0,0,1,1],target=[2,3,2,3],value=counts,color=['#aab7c4','#e57373','#4caf80','#aab7c4'])))
            st.plotly_chart(fig,use_container_width=True)
            st.write(f'Full 纠正 {counts[2]} 张，新增错误 {counts[1]} 张，净纠正 {counts[2]-counts[1]:+d} 张。')
            st.caption(f'探索性配对 McNemar p={mcnemar(counts[2],counts[1]):.4g}；同论文多图可能相关。')
    with tabs[3]:
        fig=go.Figure(go.Scatter(x=frame['Tokens'],y=frame['Macro-F1'],text=names,mode='markers+text',textposition='top center'))
        fig.update_layout(xaxis_title='成功样本 Token 总数',yaxis_title='Macro-F1',yaxis_tickformat='.0%')
        st.plotly_chart(fig,use_container_width=True)
        st.caption('仅统计共同成功样本的已记录 Token，不含失败重试成本。')
    with tabs[4]:st.dataframe(df,use_container_width=True,hide_index=True)
