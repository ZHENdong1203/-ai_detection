"""One persistent active manifest across all evaluation entry points."""
import json
import streamlit as st
from . import sample_manager as sm
from .benchmark import OUT, read_jsonl, load_b
from .sampling_ui import preview_samples
from sample_text import present
from . import frozen_text

def manager():
    st.header('统一实验样本集')
    st.caption('仅在此处抽样。Baseline、Agent、消融均使用当前激活的固定清单；已有实验不随切换而改变。')
    with st.expander('恢复历史 160 张固定样本并补齐 Caption / Context',expanded=True):
        st.caption('原始 Balanced Stratified、seed=42、Human 80 / AI 80。只读取本地图片与原论文，不重新抽样、不调用模型。补齐后生成新的冻结 ID，原始清单不变。')
        if frozen_text.ARCHIVE.exists():
            historical=frozen_text.read_frozen(frozen_text.ARCHIVE)
            rs=historical['samples']
            st.write(f"历史清单：Caption {sum(present(r.get('caption')) for r in rs)}/{len(rs)} · Context {sum(present(r.get('context')) for r in rs)}/{len(rs)}")
        else: st.warning('未找到项目内置历史清单。')
        left,right=st.columns(2)
        recover=left.button('恢复并补齐历史 160 张',disabled=not frozen_text.ARCHIVE.exists(),type='primary')
        current_text=right.button('补齐当前激活样本集',disabled=not sm.active_id())
        if recover or current_text:
            try:
                obj=frozen_text.read_frozen(frozen_text.ARCHIVE) if recover else sm.load(sm.active_id())
                with st.spinner('核对图片 SHA256 并读取原论文文本…'):
                    audit=frozen_text.enrich(obj,activate=True)
                st.session_state['frozen_text_audit']=audit
            except Exception as exc:st.error(str(exc))
        audit=st.session_state.get('frozen_text_audit')
        if audit:
            a,b,c=st.columns(3)
            a.metric('已验证图片',f"{audit['verified_images']}/{audit['total']}")
            b.metric('Caption 完整',f"{audit['caption_complete']}/{audit['total']}")
            c.metric('Context 完整',f"{audit['context_complete']}/{audit['total']}")
            if audit['new_sample_set_id']:
                st.success('已生成并激活文本完整的固定样本集（未换图）。')
                st.code(audit['new_sample_set_id'])
            else:
                st.warning('未激活新清单：请先找回缺失/哈希不一致的原图或原论文 PDF 后重试。')
                if audit['missing_text']:st.dataframe(audit['missing_text'],use_container_width=True)
                if audit['image_errors']:st.dataframe(audit['image_errors'],use_container_width=True)
            st.download_button('下载补齐审计 JSON',json.dumps(audit,ensure_ascii=False,indent=2),'frozen_text_audit.json','application/json')
    source = st.selectbox('数据来源',['A','B'],format_func=lambda x:'Dataset A（开发）' if x=='A' else 'Dataset B（独立测试）')
    strategy=st.selectbox('抽样策略',sm.STRATEGIES,format_func=lambda x:{
        'paired_balanced_stratified':'Paired Balanced Stratified（原图/生成图配对）',
        'balanced_stratified':'Balanced Stratified（类别平衡 + AI 联合分层）',
        'full':'Full Dataset（全部图片）'}[x])
    if source=='B':st.warning('仅在方法冻结后使用独立测试集；无原图配对 ID 时请选择 Balanced 或 Full。')
    a,b,c=st.columns(3)
    human=int(a.number_input('Human 张数',min_value=1,value=80,disabled=strategy=='full'))
    ai=int(b.number_input('AI 张数',min_value=1,value=80,disabled=strategy=='full'))
    seed=int(c.number_input('随机种子',min_value=0,value=42))
    if st.button('创建并激活固定样本集',type='primary'):
        try:
            rows=read_jsonl(OUT/'dataset_a_split.jsonl') if source=='A' else load_b()
            obj=sm.freeze(rows,strategy,human,ai,seed,source)
            sm.activate(obj['sample_set_id'])
            st.success('样本集已冻结并激活')
        except Exception as exc:st.error(str(exc))
    options=sm.list_sets()
    if options:
        current=sm.active_id()
        selected=st.selectbox('切换至已保存的样本集',options,index=options.index(current) if current in options else 0,format_func=lambda x:x[:20])
        if st.button('激活所选样本集'):
            sm.activate(selected);st.rerun()
        active_samples('manager')

def active_samples(key):
    sid=sm.active_id()
    if not sid:
        st.info('请先在「统一实验样本集」创建并激活清单。')
        return []
    try:
        obj=sm.load(sid)
        rows=sm.samples_for(sid)
        st.caption(f"当前冻结样本集：{sid} | {obj['source']} | {obj['strategy']} | seed={obj['seed']}")
        st.caption(f"Caption {sum(present(r.get('caption')) for r in rows)}/{len(rows)} · Context {sum(present(r.get('context')) for r in rows)}/{len(rows)}")
        preview_samples(rows,key+'_preview')
        with st.expander('查看每张冻结图片的 Caption / Context'):
            st.dataframe([{k:r.get(k) for k in ('image_id','label','candidate_id','caption','context')} for r in rows],use_container_width=True)

        st.download_button('下载冻结样本清单',json.dumps(obj,ensure_ascii=False,indent=2),sid+'.json','application/json',key=key+'_manifest')
        return rows
    except Exception as exc:
        st.error(str(exc));return []
