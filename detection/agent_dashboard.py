import pandas as pd
import streamlit as st
from .experiment import evaluate
from .paired_evaluation import audit, ai_score, conclusion, mcnemar
from .pairing_ui import render_audit

METRICS={'accuracy':'Accuracy','precision_ai':'AI Precision','recall_ai':'AI Recall','f1_ai':'AI F1','macro_f1':'Macro-F1','balanced_accuracy':'Balanced Accuracy','human_fpr':'Human FPR','auroc':'AUROC'}

def dashboard(rows):
    m=evaluate(rows)['overall']
    for keys in (list(METRICS)[:4],list(METRICS)[4:]):
        for col,k in zip(st.columns(4),keys):col.metric(METRICS[k],f'{m[k]:.2%}' if m[k] is not None else 'N/A')
    st.caption('混淆矩阵：行是真实标签，列是预测标签')
    st.dataframe(pd.DataFrame([[m['tn'],m['fp']],[m['fn'],m['tp']]],index=['Human','AI'],columns=['Human','AI']))
    groups=evaluate(rows)['by_group']
    if groups:st.bar_chart(pd.DataFrame(groups).T[['ai_recall']])

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def comparison_conclusion(x,y,ar,br,reference,verified=False):
    import math
    fixed=sum(a['prediction']==a['label'] and b['prediction']!=b['label'] for a,b in zip(ar,br))
    regressed=sum(a['prediction']!=a['label'] and b['prediction']==b['label'] for a,b in zip(ar,br))
    def delta(k):
        return None if x[k] is None or y[k] is None else (x[k]-y[k])*100
    verdict=conclusion(x,y,fixed,regressed,verified)
    st.subheader('自动实验结论')
    st.markdown('**'+verdict+'**')
    st.write(f'与 {reference} 比较，共同成功样本 {len(ar)} 张（Human {x["human"]}，AI {x["ai"]}）。')
    for k in ['accuracy','macro_f1','balanced_accuracy','recall_ai','human_fpr']:
        d=delta(k)
        if d is not None:
            st.write(f'{METRICS[k]}：{y[k]:.2%} → {x[k]:.2%}（{d:+.2f} pp'+('，越低越好' if k=='human_fpr' else '')+'）')
    st.write(f'纠正 {fixed} 张，新增错误 {regressed} 张，净纠正 {fixed-regressed:+d} 张。')
    if y['accuracy'] is not None and y['accuracy']<1:
        st.write(f'错误率相对下降 {(fixed-regressed)/(sum(b["prediction"]!=b["label"] for b in br)):.2%}（负值表示错误率上升）。')
    p=mcnemar(fixed,regressed)
    st.caption(f'探索性配对 McNemar 精确检验 p={p:.4g}（图片级独立假设；同论文多图相关时不能作为正式显著性证据）。')
    st.caption('仅描述共同成功样本；不代表全部样本或独立测试集上的改善。')


def compare(a,b,reference='Baseline',configs=None):
    pairing=audit({'Agent':a,reference:b},configs)
    render_audit(pairing,'agent_pair_audit')
    aa,bb=pairing['indices']['Agent'],pairing['indices'][reference]
    ids=pairing['common']
    if not ids:
        st.warning('无可比较样本');return
    ar,br=[aa[k] for k in ids],[bb[k] for k in ids]
    ac=(configs or {}).get('Agent',{});bc=(configs or {}).get(reference,{})
    compatible=all(ac.get(k) is not None and ac.get(k)==bc.get(k) for k in ('model','provider','input_mode'))
    verified=pairing['shared'] and not any(pairing[k] for k in ('hash_conflicts','unverified','label_conflicts')) and compatible
    if not compatible:st.warning('基础模型、提供方或输入模式不同/未知，仅作描述性比较。')
    ae,be=evaluate(ar),evaluate(br);x,y=ae['overall'],be['overall']
    def chart(fig):
        fig.update_layout(template='plotly_white',margin=dict(l=20,r=25,t=55,b=35))
        st.plotly_chart(fig,use_container_width=True)
    records=[]
    for k,label in METRICS.items():
        delta=None if x[k] is None or y[k] is None else (x[k]-y[k])*100*(-1 if k=='human_fpr' else 1)
        records.append({'指标':label,'Agent':x[k],reference:y[k],'改善(pp)':delta})
    df=pd.DataFrame(records).set_index('指标')
    st.subheader('核心性能与净改善')
    for c,k in zip(st.columns(4),['accuracy','macro_f1','recall_ai','human_fpr']):
        d=df.loc[METRICS[k],'改善(pp)'];c.metric(METRICS[k],f'{x[k]:.1%}' if x[k] is not None else 'N/A',(f'{d:+.2f} pp '+('改善' if d>0 else '恶化' if d<0 else '持平')) if pd.notna(d) else None)
    comparison_conclusion(x,y,ar,br,reference,verified)
    if pairing['full']:
        fa,fb=pairing['full']['Agent'],pairing['full'][reference]
        st.write(f"固定全样本准确率：{fb['accuracy']:.2%} → {fa['accuracy']:.2%}（{(fa['accuracy']-fb['accuracy'])*100:+.2f} pp）")
        if fa['coverage']<1 or fb['coverage']<1:
            st.warning('存在拒判、失败或未执行；共同有效样本结论不能替代全样本表现。')
        if fa['accuracy']<=fb['accuracy']:
            st.info('固定全样本准确率未提高，不能仅凭共同有效样本指标判断整体改善。')
    tabs=st.tabs(['性能画像','错误迁移','细分表现','置信度与成本','明细'])
    with tabs[0]:
        keys=[k for k in METRICS if k!='human_fpr' and x[k] is not None and y[k] is not None]
        if len(keys)>=3:
            labels=[METRICS[k] for k in keys];fig=go.Figure()
            for name,m,color in [(reference,y,'#94a3b8'),('Agent',x,'#2563eb')]:
                v=[m[k]*100 for k in keys];fig.add_trace(go.Scatterpolar(r=v+v[:1],theta=labels+labels[:1],fill='toself',opacity=.65,name=name,line=dict(color=color)))
            fig.update_layout(title='多维性能雷达图',polar=dict(radialaxis=dict(range=[0,100],ticksuffix='%')),height=480);chart(fig)
        fig=go.Figure()
        for k in METRICS:
            if x[k] is None or y[k] is None:continue
            fig.add_trace(go.Scatter(x=[y[k]*100,x[k]*100],y=[METRICS[k]]*2,mode='lines',line=dict(color='#a0aec0',width=3),showlegend=False,hoverinfo='skip'))
        for name,m,color in [(reference,y,'#64748b'),('Agent',x,'#2563eb')]:
            fig.add_trace(go.Scatter(x=[m[k]*100 if m[k] is not None else None for k in METRICS],y=list(METRICS.values()),mode='markers',marker=dict(size=12,color=color),name=name))
        fig.update_layout(title='哑铃图：指标差距（FPR 越低越好）',xaxis=dict(range=[0,105],ticksuffix='%'),height=430);chart(fig)
        d=df['改善(pp)'].dropna();fig=go.Figure(go.Bar(x=d.values,y=d.index,orientation='h',marker_color=['#059669' if v>=0 else '#dc2626' for v in d],text=[f'{v:+.2f} pp' for v in d],textposition='auto'));fig.update_layout(title='改善方向与幅度',height=400);chart(fig)
    with tabs[1]:
        counts=[0]*4
        for k in ids:
            i=int(bb[k]['prediction']!=bb[k]['label']);j=int(aa[k]['prediction']!=aa[k]['label']);counts[i*2+j]+=1
        fig=go.Figure(go.Sankey(node=dict(label=['Baseline 正确','Baseline 错误','Agent 正确','Agent 错误'],color=['#64748b','#94a3b8','#2563eb','#dc2626']),link=dict(source=[0,0,1,1],target=[2,3,2,3],value=counts,color=['rgba(100,116,139,.3)','rgba(220,38,38,.5)','rgba(5,150,105,.5)','rgba(148,163,184,.4)'])));fig.update_layout(title='同一图片的预测正确性迁移',height=380);chart(fig)
        st.write(f'纠正 {counts[2]} 张；新增错误 {counts[1]} 张；净纠正 {counts[2]-counts[1]} 张。')
        fig=make_subplots(rows=1,cols=2,subplot_titles=[reference,'Agent'])
        for i,m in enumerate([y,x],1):
            z=[[m['tn'],m['fp']],[m['fn'],m['tp']]];fig.add_trace(go.Heatmap(z=z,x=['Human','AI'],y=['Human','AI'],text=z,texttemplate='%{text}',coloraxis='coloraxis'),row=1,col=i);fig.update_yaxes(autorange='reversed',row=1,col=i)
        fig.update_layout(title='配对混淆矩阵（行真实、列预测）',coloraxis=dict(colorscale='Blues'),height=350);chart(fig)
        choice=st.radio('查看样本',['纠正错误','新增错误'],horizontal=True)
        selected=[k for k in ids if (bb[k]['prediction']!=bb[k]['label'] and aa[k]['prediction']==aa[k]['label']) if choice=='纠正错误'] if choice=='纠正错误' else [k for k in ids if bb[k]['prediction']==bb[k]['label'] and aa[k]['prediction']!=aa[k]['label']]
        if selected:
            k=st.selectbox('样本 ID',selected);st.write({'真实标签':aa[k]['label'],'Baseline':bb[k]['prediction'],'Agent':aa[k]['prediction']})
            if aa[k].get('image_path'):
                try:st.image(aa[k]['image_path'])
                except Exception:st.caption('图片路径不可访问')
        else:st.info('该类别无样本')
    with tabs[2]:
        groups=sorted(ae['by_group'].keys()&be['by_group'].keys());groups=[k for k in groups if ae['by_group'][k]['ai_recall'] is not None and be['by_group'][k]['ai_recall'] is not None]
        if groups:
            fig=go.Figure(go.Heatmap(z=[[be['by_group'][k]['ai_recall']*100,ae['by_group'][k]['ai_recall']*100] for k in groups],x=[reference,'Agent'],y=[f"{k} (n={ae['by_group'][k]['n_ai']})" for k in groups],colorscale='Blues',zmin=0,zmax=100,texttemplate='%{z:.1f}%'));fig.update_layout(title='生成模型 / 模式 AI Recall 热力图',height=max(350,35*len(groups)+100));chart(fig)
        else:st.info('无可用 AI 分组')
    with tabs[3]:
        import math
        fig=go.Figure()
        for name,rows in [(reference,br),('Agent',ar)]:
            pairs=[]
            for r in rows:
                score=ai_score(r)
                if score is not None:pairs.append((score,r['label']))
            p=sum(l for _,l in pairs);n=len(pairs)-p
            if len(pairs)!=len(rows) or not p or not n:continue
            t=f=0;xs=[0];ys=[0]
            for score in sorted({s for s,_ in pairs},reverse=True):
                t+=sum(l for s,l in pairs if s==score);f+=sum(1-l for s,l in pairs if s==score);xs.append(f/n);ys.append(t/p)
            fig.add_trace(go.Scatter(x=xs,y=ys,name=name,mode='lines'))
        if fig.data:
            fig.add_trace(go.Scatter(x=[0,1],y=[0,1],line=dict(dash='dash'),name='Random'));fig.update_layout(title='ROC（自报置信度，探索性）',xaxis_title='FPR',yaxis_title='TPR');chart(fig)
        else:st.info('置信度不完整或缺少类别，无法绘制 ROC')
        for name,rows in [(reference,br),('Agent',ar)]:
            vals=pd.to_numeric(pd.Series([r.get('latency_s') for r in rows]),errors='coerce').dropna()
            st.write(f'{name} 延迟中位数：{vals.median():.2f} s（{len(vals)}/{len(rows)}）' if len(vals) else f'{name} 无延迟记录')
        st.caption('未确认两组 Token 字段口径一致，不计算成本提升。')
    with tabs[4]:
        st.dataframe(df);st.download_button('下载对比 CSV',df.to_csv().encode('utf-8-sig'),'agent_comparison.csv')
