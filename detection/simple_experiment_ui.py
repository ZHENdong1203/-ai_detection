"""Minimal experiment front end. All prediction logic remains in existing runners."""
import pandas as pd
import streamlit as st
from . import fixed_cohort as cohort, simple_results as results, simple_execution as execution
from . import enhanced_baseline as eb, v82_agent_experiment as v8, v7
from .baseline import model_settings
from .baseline_result_ui import render_result_detail
from .ui_display import arrow_safe_records
from .benchmark import OUT, read_jsonl
from sample_text import present

MODES={'image_only':'Image-only','context_aware':'Image + Caption + Context'}
PROVIDERS={'gpt':'GPT','qwen':'Qwen-VL'}
def pct(x): return '—' if x is None else f'{x:.2%}'

def get_samples():
    try:
        # Resolve locally, with actual SHA256 checks on every run in the backend.
        if 'simple_verified_sid' not in st.session_state:
            try:
                verified=cohort.resolve(verify=True)
                st.session_state['simple_verified_sid']=verified[0]['sample_set_id']
            except (OSError,ValueError,KeyError,TypeError):
                pass
        sid=st.session_state.get('simple_verified_sid')
        samples=cohort.sm.samples_for(sid) if sid else cohort.resolve()
        if not sid: st.warning('未找到全部可校验的本地图片。可以查看历史结果；运行前请保留或还原原始 data 目录。')
        complete=sum(all(present(s.get(k)) for k in ('caption','context')) for s in samples)
        st.caption(f'固定数据集：160 张 · Human 80 / AI 80 · Caption + Context 完整 {complete}/160')
        if complete<160:
            with st.expander('补齐原论文文本（可选）'):
                if st.button('从本地原论文补齐 Caption / Context',key='simple_repair'):
                    try:
                        audit=cohort.repair_text()
                        if audit['new_sample_set_id']:
                            st.session_state.pop('simple_verified_sid',None);st.rerun()
                        else: st.warning(f"仍缺少 {len(audit['missing_text'])} 张原论文文本；图片校验失败 {len(audit['image_errors'])} 张。请核对本地数据。")
                    except Exception as exc: st.error(str(exc))
        return samples
    except (OSError,ValueError,KeyError,TypeError) as exc:
        st.error('固定数据集读取失败：'+str(exc));return []

def config(samples,key,kind,methods=(),provider=None,mode=None):
    cols=st.columns(2)
    if provider is None:
        provider=cols[0].selectbox('检测模型',list(PROVIDERS),format_func=PROVIDERS.get,key=key+'_provider')
    else: cols[0].caption('检测模型：GPT + Qwen')
    if mode is None:
        mode=cols[1].selectbox('输入方式',list(MODES),format_func=MODES.get,key=key+'_mode')
    cols[0].caption('模型 ID：'+(model_settings('gpt')[2]+' + '+model_settings('qwen')[2] if methods and set(methods)<=set(eb.ENSEMBLE) else model_settings(provider)[2]))
    reuse=st.checkbox('复用匹配的历史 Baseline',value=True,key=key+'_reuse')
    default=execution.default_id(kind,samples,provider,mode,methods)
    name=st.text_input('实验 ID（相同配置续跑，新 ID 重跑）',default,key=key+'_id_'+default)
    try: cohort.input_ready(samples,mode);ready=True
    except ValueError as exc: st.warning(str(exc));ready=False
    return provider,mode,reuse,name,ready

def progress_ui():
    bar=st.progress(0);status=st.empty()
    return lambda i,n:bar.progress(i/n,text=f'处理进度 {i}/{n}'), lambda msg:status.caption(str(msg))

def run_label(e):
    c=e['config']
    return f"{results.title(c)} · {c['model']} · {MODES[c['input_mode']]} · {e['full']['valid']}/160 · {e['name']}"

def pick(entries,key,preferred=None):
    if not entries:st.info('暂无符合固定 160 张样本的已保存结果。');return None
    names={e['name']:e for e in entries}
    selected=st.selectbox('查看实验结果',list(names),index=list(names).index(preferred) if preferred in names else 0,format_func=lambda n:run_label(names[n]),key=key)
    return names[selected]

def show_result(entry,key):
    f=entry['full'];o=entry['overall']
    for col,(label,value) in zip(st.columns(5), [('Accuracy',f['accuracy']),('Macro F1',f['macro_f1']),('AI Recall',f['ai_recall']),('Human FPR',f['human_fpr']),('Coverage',f['coverage'])]):
        col.metric(label,pct(value))
    st.caption(f"有效预测 {f['valid']}/160 · 正确 {f['correct']}/160 · 全样本分母固定")
    if f['valid']<160: st.warning('存在失败、拒判或未完成样本；全样本指标未将其计为正确。')
    st.dataframe([{'真实标签':'Human','预测 Human':o['tn'],'预测 AI':o['fp']},
                  {'真实标签':'AI','预测 Human':o['fn'],'预测 AI':o['tp']}],hide_index=True,width="stretch")

def detail(entry,key):
    if st.checkbox('查看详细指标、误判案例及结果下载',key=key+'_show'):
        render_result_detail(entry['folder'],key=key+'_detail')

def metric_row(e):
    c=e['config'];f=e['full'];o=e['overall']
    return {'方法':results.title(c),'模型':c['model'],'输入':MODES[c['input_mode']],
            '有效/总样本':f"{f['valid']}/160",'Accuracy':f['accuracy'],'Macro F1':f['macro_f1'],
            'Balanced Acc':f['balanced_accuracy'],'AI Recall':f['ai_recall'],'Human FPR':f['human_fpr'],
            'AUROC (有效样本)':o['auroc'],'Coverage':f['coverage'],'文本版本':e['text_key'][:10] or '—','实验 ID':e['name']}
def table(entries,key):
    if not entries:st.info('暂无结果。');return
    df=pd.DataFrame([metric_row(e) for e in entries])
    shown=df.copy()
    for col in ('Accuracy','Macro F1','Balanced Acc','AI Recall','Human FPR','AUROC (有效样本)','Coverage'):
        shown[col]=shown[col].map(lambda x:pct(x) if pd.notna(x) else '—')
    st.dataframe(shown,hide_index=True,width="stretch")
    st.download_button('下载汇总 CSV',df.to_csv(index=False).encode('utf-8-sig'),key+'.csv','text/csv',key=key+'_csv')

def compare(agent,entries,key):
    options=[e for e in results.baselines(entries) if results.comparable(agent,e)]
    if not options:
        st.info('暂无相同输入和固定图片的 Baseline 可对比。');return
    c=agent['config']; names={e['name']:e for e in options}
    preferred=c.get('v8_baseline_run')
    if preferred not in names:
        preferred=next((e['name'] for e in options if e['config']['method']=='baseline' and e['config']['model']==c['model']),options[0]['name'])
    selected=st.selectbox('对比 Baseline',list(names),index=list(names).index(preferred),format_func=lambda n:run_label(names[n]),key=key)
    base=names[selected]
    columns=[('accuracy','Accuracy'),('macro_f1','Macro F1'),('balanced_accuracy','Balanced Acc'),('ai_recall','AI Recall'),('human_fpr','Human FPR'),('coverage','Coverage')]
    data=[]
    for k,label in columns:
        a,b=agent['full'][k],base['full'][k]
        data.append({'指标':label,'Baseline':pct(b),'Agent':pct(a),'变化（百分点）':f'{100*(a-b):+.2f}' if a is not None and b is not None else '—'})
    st.dataframe(data,hide_index=True,width="stretch")
    chart=pd.DataFrame({'Baseline':{label:base['full'][k] for k,label in columns[:4]},'Agent':{label:agent['full'][k] for k,label in columns[:4]}})
    st.bar_chart(chart)
    audit=results.paired(agent,base)
    st.caption(f"共同有效样本 {audit['common']}/160 · 修正 {audit['fixed']} 张 · 新增误判 {audit['regressed']} 张 · McNemar p={audit['p']:.4g}（探索性）")
    delta=100*(agent['full']['accuracy']-base['full']['accuracy'])
    st.write(f"全样本 Accuracy {'提高' if delta>0 else '下降' if delta<0 else '持平'} {abs(delta):.2f} 个百分点。")
    if agent['full']['valid']<160 or base['full']['valid']<160: st.warning('存在无效预测；共同有效样本检验不能替代全样本比较。')
    if c['model']!=base['config']['model']:st.caption('模型不同，结果仅为方法间比较，不单独归因于 Agent。')
    st.caption('Dataset A 为开发集，使用分组 OOF（V8.1/V8.2 为嵌套分组门控）；不作为独立测试集结论。')

def baseline():
    st.header('Baseline 实验')
    samples=get_samples()
    if not samples:return
    st.subheader('参数配置')
    methods=['direct',*eb.METHODS,'all']
    selected=st.selectbox('Baseline 方法',methods,format_func=lambda k:'Direct VLM（单次检测）' if k=='direct' else '批量运行全部增强 Baseline' if k=='all' else eb.TITLES[k],key='simple_baseline_method')
    methods=eb.METHODS if selected=='all' else (selected,)
    provider,mode,reuse,name,ready=config(samples,'simple_baseline','base' if selected=='direct' else 'enh',methods,provider='gpt' if selected in eb.ENSEMBLE else None)
    if selected=='all': st.caption('集成方法同时使用 GPT 和 Qwen；其余增强方法使用所选模型。')
    unknown=False
    if selected!='direct' and name and name not in ('.','..') and all(c.isascii() and (c.isalnum() or c in '_.-') for c in name):
        if any(r.get('status')=='unknown_usage' for r in read_jsonl(OUT/'enhanced_baseline_runs'/name/'failed_calls.jsonl')):
            st.warning('上次部分调用计费状态未知，请核对供应商账单后续跑。')
            unknown=st.checkbox('已核对账单，确认续跑',key='simple_baseline_ack')
            ready=ready and unknown
    if st.button('开始 / 继续运行',type='primary',key='simple_baseline_start',disabled=not ready):
        progress,notify=progress_ui()
        try:
            output=execution.run_baseline(samples,provider,mode,methods,name,reuse,progress,notify,unknown)
            if selected=='direct':folder=output[2];success=output[1]['full_sample']['valid']
            else:
                out,_=output
                folder=out[methods[0]][2];success=out[methods[0]][1]['full_sample']['valid']
            st.session_state['simple_base_preferred']=folder.name
            st.session_state.pop('simple_base_result',None)
            (st.success if success==160 else st.warning)(f'已保存实验结果，有效预测 {success}/160。')
        except Exception as exc:st.error('运行中断：'+str(exc))
    entries=results.baselines(results.catalog())
    st.subheader('实验结果')
    entry=pick(entries,'simple_base_result',st.session_state.get('simple_base_preferred'))
    if entry:
        show_result(entry,'base');detail(entry,'simple_base_'+entry['name'])
    st.subheader('所有 Baseline 汇总')
    st.caption('每个方法、模型、输入、Prompt 和文本版本取最新完整实验；没有完整实验则列出最新部分结果。全样本指标以 160 张为分母，不按得分挑选。')
    table(results.latest_methods(entries),'baseline_summary')

def agent_effect(entry,entries,key,ablation=False):
    """A descriptive version overview and a strictly matched V8.2 evidence contrast."""
    st.subheader('Agent 版本与人工证据效果')
    matching=results.version_overview(entries,entry)
    if matching:
        st.caption('同一模型、冻结图片、输入和评估模式；每种配置默认取最新完整结果，当前选中实验优先，不按准确率筛选。')
        rows=[{**metric_row(e),'人工证据配置':results.AGENT_SETTING_LABELS[results.agent_setting(e['config'])]} for e in matching]
        df=pd.DataFrame(rows);shown=df.copy()
        for c in ('Accuracy','Macro F1','Balanced Acc','AI Recall','Human FPR','AUROC (有效样本)','Coverage'):
            shown[c]=shown[c].map(lambda v:pct(v) if pd.notna(v) else '—')
        st.dataframe(shown,hide_index=True,width="stretch")
        st.download_button('下载版本对比 CSV',df.to_csv(index=False).encode('utf-8-sig'),'agent_versions.csv','text/csv',key=key+'_versions_csv')
        st.caption('V8.1 与 V8.2 的规划输入也不同，跨版本差异仅为整体架构对比，不能单独归因于人工证据。')
    pairs=results.human_evidence_pairs(entries,entry)
    if not pairs:
        st.info('暂无同批、同条件的 V8.2 人工证据开启/关闭完整结果。请选择消融实验中的“人工证据专项对照”。')
        return
    options={on['name']:(on,off) for on,off in pairs}
    chosen=st.selectbox('人工证据专项结果',list(options),format_func=lambda n:n+' · 同批开启/关闭',key=key+'_evidence_pair')
    on,off=options[chosen];effect=results.evidence_effect(on,off)
    h={}
    try:
        h=v7.load_json(on['folder']/'metrics.json').get('v8_report',{}).get('human_evidence_knowledge',{})
        if h:
            st.caption(f"开启组知识来源：七类规则 · 安全标注 {h.get('source_count',0)} 张 · 标注驱动的优先维度 {', '.join(h.get('focused_dimensions',[])) or '无'}")
            if not h.get('focused_dimensions'):st.caption('此批次开启组实际只使用七类规则，不能将差异归因于额外的标注统计优先级。')
    except (OSError,ValueError,KeyError,TypeError):pass
    rows=[]
    pp=lambda x:'—' if x is None else f'{100*x:+.2f}'
    for k,label in results.EFFECT_METRICS:
        data=effect['metrics'][k]
        rows.append({'指标':label,'人工证据关闭':pct(data['off']),'人工证据开启':pct(data['on']),'变化（百分点）':pp(data['delta'])})
    st.dataframe(rows,hide_index=True,width="stretch")
    pair=effect['paired'];lo,hi=pair['paper_cluster_bootstrap_ci95']
    delta=effect['metrics']['accuracy']['delta']
    direction='提高' if delta>0 else '下降' if delta<0 else '持平'
    st.write(f"开启人工证据后，Accuracy {direction} {abs(delta)*100:.2f} 个百分点；修正 {pair['fixed']} 张、新增误判 {pair['regressed']} 张，共 {effect['changed_predictions']} 张预测改变。")
    st.caption(f"同批共同有效样本 {effect['n']} 张 · 按论文/来源分组 bootstrap 95% CI [{lo*100:+.2f}, {hi*100:+.2f}] pp · 图像级 McNemar p={pair['mcnemar_exact_image_level_p']:.4g}（探索性）")
    st.caption('Human FPR 下降代表更少的人类图误报。分组区间条件于本批预测，不代表独立测试或模型随机性；开发集不得当作独立测试结论。')
    st.dataframe([{'真实类别':name,'关闭错误→开启正确':d['fixed'],'关闭正确→开启错误':d['regressed']} for name,d in effect['per_class'].items()],hide_index=True,width="stretch")
    labels={'api_calls':'逻辑 API 次数','optional_tool_calls':'补充工具次数','prompt_tokens':'Prompt tokens','completion_tokens':'Completion tokens','review_calls':'反思调用次数','review_rate':'反思触发率'}
    cost=[]
    for k,d in effect['cost'].items():
        cost.append({'项目':labels[k],'关闭':pct(d['off']) if k=='review_rate' else d['off'],'开启':pct(d['on']) if k=='review_rate' else d['on'],'变化':pp(d['delta'])+' pp' if k=='review_rate' else d['delta']})
    with st.expander('人工证据带来的调用与工具成本'):
        # The same display column contains counts/tokens and formatted percentages.
        # Convert only this view, keeping effect['cost'] numeric for CSV export.
        cost_df=pd.DataFrame(cost).astype('string')
        st.dataframe(cost_df,hide_index=True,width="stretch")
        st.caption('逻辑路径开销；实际嵌套训练候选的并集采集可能产生额外调用。')
    export={'off_run':effect['off_run'],'on_run':effect['on_run'],'stage':effect['stage'],'n':effect['n'],
            'fixed':pair['fixed'],'regressed':pair['regressed'],'changed':effect['changed_predictions'],
            'mcnemar_p':pair['mcnemar_exact_image_level_p'],'cluster_ci_low_pp':100*lo,'cluster_ci_high_pp':100*hi,
            'knowledge_mode':h.get('mode'),'safe_annotation_count':h.get('source_count'),
            'focused_dimensions':','.join(h.get('focused_dimensions',[])),
            **{k:on['config'].get(k) for k in ('provider','model','input_mode','sample_set_id','prompt_hash','v8_bundle_sha256','human_evidence_profile_sha256','v8_baseline_run')}}
    for k,d in effect['metrics'].items():
        for j,v in d.items():export[k+'_'+j+('_pp' if j=='delta' else '')]=100*v if j=='delta' and v is not None else v
    for k,d in effect['cost'].items():
        for j,v in d.items():export[k+'_'+j]=v
    for name,d in effect['per_class'].items():
        for j,v in d.items():export[name+'_'+j]=v
    st.download_button('下载人工证据专项对比 CSV',pd.DataFrame([export]).to_csv(index=False).encode('utf-8-sig'),'human_evidence_effect.csv','text/csv',key=key+'_effect_csv')

def agent(ablation=False):
    key='simple_ablation' if ablation else 'simple_agent'
    st.header('消融实验' if ablation else 'Agent 实验')
    samples=get_samples()
    if not samples:return
    # Restore completed stage-only runs once per session, without model calls.
    if not st.session_state.get('simple_v8_recover_checked'):
        with st.spinner('检查已完成的历史 Agent 结果…'):
            warnings=execution.recover_completed()
        st.session_state['simple_v8_recover_checked']=True
        st.session_state['simple_v8_recover_warnings']=warnings
    warnings=st.session_state.get('simple_v8_recover_warnings',[])
    if warnings:
        st.warning('部分历史结果无法离线恢复，请保留原缓存与依赖版本。')
        with st.expander('恢复失败详情'):st.write(warnings)
    st.subheader('参数配置')
    version=st.selectbox('Agent 架构版本',('v82','v81'),format_func=lambda v:'V8.2（人工证据可配置）' if v=='v82' else 'V8.1（原版）',key=key+'_version')
    human_enabled=version=='v82'
    experiment_kind='single'
    if not ablation:
        if version=='v82':
            human_enabled=st.checkbox('启用人工证据引导（V1–V7）',value=True,key=key+'_human_enabled')
            st.caption('关闭后仍运行 V8.2 的图像规划、工具、门控、复核和融合，不读取本地人工标注；不是 V8.1。')
        else:st.caption('原版 V8.1 规划、门控、独立反思与融合，不使用人工证据模块。')
    elif version=='v82':
        choices={'evidence_pair':'人工证据专项对照（开启 vs 关闭）','all':'V8.2 完整消融','focus':'专项对照 + 标注优先级消融（可选）'}
        experiment_kind=st.selectbox('消融方案',list(choices),format_func=choices.get,key=key+'_v82_ablation_type')
        st.caption('同一批使用相同冻结图片、模型、原始 Baseline、工具预算、门控与融合；专项对照无需重复运行其他消融。')
        if experiment_kind=='focus':st.caption('仅在安全标注产生额外优先检查维度时可运行“仅七类规则”对照。')
    else:
        experiment_kind='all';st.caption('运行原版 V8.1 完整消融，保留 V8.1 原协议。')
    spec=execution.agent_run_spec(version,experiment_kind,human_enabled)
    variants=spec.variants
    provider,mode,reuse,name,ready=config(samples,key,spec.id_kind,variants)
    if st.button('批量消融 / 继续运行' if ablation else '开始 / 继续运行',type='primary',key=key+'_start',disabled=not ready):
        progress,notify=progress_ui()
        try:
            out=execution.run_configured_agent(samples,provider,mode,spec,name,reuse,progress,notify)
            if spec.preferred_variant in out:
                rows,metrics,folder=out[spec.preferred_variant]
                if len(rows)==160:
                    st.session_state[key+'_preferred']=folder.name
                    st.session_state.pop(key+'_result',None)
                    st.success('运行完成，已保存 160 张预测。')
                else:
                    ex=metrics.get('execution',{})
                    st.warning(f"证据已收齐 {ex.get('evidence_complete',0)}/160；使用相同实验 ID 继续运行。")
                    if ex.get('failures'):st.dataframe(ex['failures'],width="stretch")
        except Exception as exc:st.error('运行中断：'+str(exc))
    entries=results.catalog()
    full=[e for e in entries if results.agent_setting(e['config']) is not None]
    if ablation:
        groups={e['config']['v8_stage_run_id'] for e in entries if e['config'].get('method')=='multi_agent' and e['config'].get('ablation') in ('no_planning','no_conflict_gate','no_reflection','fixed_tools','no_human_evidence','no_annotation_focus')}
        full=[e for e in full if e['config'].get('ablation')=='full' and e['config']['v8_stage_run_id'] in groups]
    st.subheader('实验结果')
    st.caption('结果列表同时保留 V8.1、V8.2 开启/关闭及历史 V8；与当前运行参数独立。')
    entry=pick(full,key+'_result',st.session_state.get(key+'_preferred'))
    if not entry:return
    if ablation:
        stage=entry['config']['v8_stage_run_id']
        subset=[e for e in entries if e['config'].get('v8_stage_run_id')==stage]
        order={'baseline':0,**{k:i+1 for i,k in enumerate(v8.ALL_ABLATIONS)}}
        subset=sorted(subset,key=lambda e:order.get(e['config'].get('ablation','baseline'),99))
        table(subset,'ablation_summary')
        behavior=[]
        for e in subset:
            try:
                m=v7.load_json(e['folder']/'metrics.json')
                c=m.get('cost') or m.get('v8_report',{}).get('agent_behavior',{}).get('baseline',{})
                if not c and e['config']['method']=='baseline':
                    c={'api_calls':sum(int(r.get('api_calls') or 1) for r in e['rows'].values()),'review_rate':0,'optional_tool_calls':0}
                pair=results.paired(entry,e)
                diffs=sum(entry['rows'][i]['prediction']!=e['rows'][i]['prediction'] for i in set(entry['rows'])&set(e['rows']))
                behavior.append({'方法':results.title(e['config']),'逻辑 API 次数':c.get('api_calls'),'补充工具次数':c.get('optional_tool_calls'),
                                 '反思率':pct(c.get('review_rate')),'与 Full 不同预测数':diffs,'Full 修正':pair['fixed'],'Full 新增误判':pair['regressed']})
            except (OSError,ValueError,KeyError,TypeError):continue
        if behavior:
            st.markdown('**Agent 执行与逐图配对诊断**')
            st.dataframe(arrow_safe_records(behavior),hide_index=True,width="stretch")
            st.caption('逻辑 API 次数是各组持有的预测路径成本，实际采集还包含嵌套训练折候选证据；不按准确率修改结果。')
            st.download_button('下载 Agent 行为与配对 CSV',pd.DataFrame(behavior).to_csv(index=False).encode('utf-8-sig'),'agent_behavior.csv','text/csv',key=key+'_behavior')

    try:
        m=v7.load_json(entry['folder']/'metrics.json')
        human=m.get('v8_report',{}).get('human_evidence_knowledge')
        setting=results.agent_setting(entry['config'])
        if setting=='v82_off':
            st.caption('人工证据：关闭（非 V8.1），此预测路径不使用人工规则或标注统计。')
        elif human and setting in ('v82_on','v82_rubric'):
            mode='仅七类证据检查规则（不使用统计优先级）' if setting=='v82_rubric' else '安全隔离的标注知识' if human['mode']=='isolated_annotation_profile' else '仅七类证据检查规则'
            focus=[] if setting=='v82_rubric' else human['focused_dimensions']
            st.caption(f"人工证据知识：{mode} · Profile 可用独立来源 {human['source_count']} 张 · 本组优先检查 {', '.join(focus) or '无'}")
            with st.expander('人工证据来源审计与七类检查覆盖率'):
                st.write(human['audit'])
                from .human_evidence_knowledge import RUBRIC
                checks=m.get('cost',{}).get('human_evidence_checks',{})
                if checks:
                    st.dataframe([{'阶段':phase,'维度':k,'名称':RUBRIC[k]['name'],**{status:counts.get(status,0) for status in ('present','absent','uncertain','not_assessed')}} for phase,ds in checks.items() for k,counts in ds.items()],hide_index=True,width="stretch")
                st.caption('模型检查记录是预测证据，不是人工真值；未检查不计作无异常。')
                if st.button('核对人工双方共同记录的异常（仅事后分析）',key=key+'_human_audit_'+entry['name']):
                    from .human_evidence_knowledge import posthoc_positive_audit
                    audit=posthoc_positive_audit(entry['rows'].values())
                    st.session_state[key+'_human_audit_result_'+entry['name']]=audit
                audit=st.session_state.get(key+'_human_audit_result_'+entry['name'])
                if audit:
                    st.caption(f"共同标注且预测有效的图片：{audit['matched_joint_images']} 张。只核对双方确认的异常；未标注维度不是负例。")
                    st.dataframe(audit['rows'],hide_index=True,width="stretch")
                    st.download_button('下载人工证据对照 CSV',pd.DataFrame(audit['rows']).to_csv(index=False).encode('utf-8-sig'),'human_evidence_audit.csv','text/csv',key=key+'_human_csv_'+entry['name'])

    except (OSError,ValueError,TypeError,KeyError):pass
    show_result(entry,key)
    if not ablation:
        try:
            c=v7.load_json(entry['folder']/'metrics.json').get('cost',{})
            if c:st.caption(f"逻辑 API 次数：{c.get('api_calls','—')} · 补充工具次数：{c.get('optional_tool_calls','—')} · Reflection 触发率：{pct(c.get('review_rate'))}")
        except (OSError,ValueError,TypeError):pass
    st.subheader('与 Baseline 对比')
    compare(entry,entries,key+'_compare_'+entry['name'])
    agent_effect(entry,entries,key+'_effect_'+entry['name'],ablation)
    detail(entry,key+'_'+entry['name'])
