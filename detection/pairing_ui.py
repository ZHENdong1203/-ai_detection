import pandas as pd
import streamlit as st
from .paired_evaluation import mcnemar

def render_audit(a, key):
    st.subheader('实验配对审计')
    st.write({'固定样本集':a['sample_set_id'] or '不同或历史未冻结清单','目标/共同记录':a['target'],
              '共同有效预测':len(a['common']),'标签/元数据冲突':a['label_conflicts'],
              '哈希冲突':a['hash_conflicts'],'缺失哈希':a['unverified'],'实验记录数':a['record_counts']})
    if not a['shared']:st.warning('未共享同一冻结清单：仅展示共同记录的描述性结果，无法确定共同全样本分母。')
    if a['unverified']:st.warning('历史记录缺少执行时 SHA256；不能确认原始图片字节相同。')
    if a['full']:
        table=[]
        for name,m in a['full'].items():
            table.append({'实验':name,'总数':m['n'],'有效预测':m['valid'],'正确':m['correct'],
                          '全样本 Accuracy':m['accuracy'],'有效样本 Accuracy':m['selective_accuracy'],
                          '覆盖率':m['coverage'],'拒判率':m['abstention_rate'],'全样本 Macro-F1':m['macro_f1'],
                          '全样本 Balanced Accuracy':m['balanced_accuracy'],'全样本 AI Recall':m['ai_recall'],
                          '全样本 Human FPR':m['human_fpr'],**m['states']})
        st.dataframe(pd.DataFrame(table),hide_index=True,use_container_width=True)
        st.caption('全样本 Accuracy = 正确数 / 冻结样本数；拒判、失败、未执行及身份不一致均不计正确。')
    if a['full'] and len(a['full'])==2:
        x,y=list(a['full'])
        fixed=sum(d[x+'_state']=='correct' and d[y+'_state']!='correct' for d in a['details'])
        regressed=sum(d[x+'_state']!='correct' and d[y+'_state']=='correct' for d in a['details'])
        st.caption(f'全样本配对正确性（含拒判/失败/未执行）：{x} 净纠正 {fixed-regressed:+d} 张；McNemar p={mcnemar(fixed,regressed):.4g}（探索性；未校正论文内相关性）。')
    df=pd.DataFrame(a['details'])
    st.download_button('下载逐图配对审计 CSV',df.to_csv(index=False).encode('utf-8-sig'),'paired_audit.csv','text/csv',key=key)
