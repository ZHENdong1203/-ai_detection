"""Shared sampling preview for Baseline and Agent experiments."""
import json
from collections import Counter
import pandas as pd
import streamlit as st
from .benchmark import stratum, sample_fingerprint


def preview_samples(rows,key):
    h=sum(r['label']==0 for r in rows); a=sum(r['label']==1 for r in rows)
    st.caption(f'Human: {h} | AI: {a} | 样本指纹: {sample_fingerprint(rows)}')
    with st.expander('查看抽样分布 / 下载样本清单'):
        counts=Counter(stratum(r) for r in rows if r['label']==1)
        if counts:
            df=pd.DataFrame([{'Generator':g,'Mode':m,'Count':n} for (g,m),n in sorted(counts.items())])
            st.dataframe(df,use_container_width=True)
            st.bar_chart(df.pivot(index='Generator',columns='Mode',values='Count').fillna(0))
        st.caption('分层平衡受实际可用配对及论文数量限制，不保证各组合完全等量。')
        st.download_button('下载样本清单 JSONL',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),f'samples_{sample_fingerprint(rows)}.jsonl',key=key+'_manifest')
