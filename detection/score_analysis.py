"""Offline exploratory threshold analysis; never modifies saved predictions."""
from .paired_evaluation import ai_score

def score(row):
    v=ai_score(row)
    if v is None:raise ValueError('Invalid score')
    return v

def render(rows):
    import streamlit as st
    import pandas as pd
    from sklearn.metrics import roc_curve, precision_recall_curve, f1_score, accuracy_score, roc_auc_score
    with st.expander('离线评分分析 / 阈值扫描'):
        st.warning('探索性分析：不得在独立测试集上选择阈值。不会修改原始实验结果。旧版分数由预测类别与置信度转换。')
        valid=[]
        for r in rows:
            try:
                if r.get('label') in (0,1):valid.append((r['label'],score(r)))
            except (ValueError,KeyError,TypeError):pass
        if len({y for y,s in valid})<2:st.info('需要两个类别的有效评分');return
        y,s=zip(*valid);fpr,tpr,_=roc_curve(y,s);p,r,_=precision_recall_curve(y,s)
        st.metric('AUROC',f'{roc_auc_score(y,s):.4f}')
        st.line_chart(pd.DataFrame({'FPR':fpr,'TPR':tpr}).set_index('FPR'))
        st.line_chart(pd.DataFrame({'Recall':r,'Precision':p}).set_index('Recall'))
        records=[]
        for t in [i/100 for i in range(1,101)]:
            pred=[int(v>=t) for v in s];records.append({'threshold':t,'Accuracy':accuracy_score(y,pred),'Macro-F1':f1_score(y,pred,average='macro',zero_division=0)})
        df=pd.DataFrame(records);st.line_chart(df.set_index('threshold'));st.dataframe(df.sort_values('Macro-F1',ascending=False).head(10))
        st.download_button('下载阈值扫描',df.to_csv(index=False),'threshold_sweep.csv')
