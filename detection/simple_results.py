"""Read-only catalog and paired comparisons for the fixed 160-image experiment."""
from . import fixed_cohort as cohort, sample_manager as sm, v7
from .benchmark import OUT, read_jsonl
from .experiment import evaluate
from .paired_evaluation import full_metrics, state, mcnemar
from .enhanced_baseline import TITLES
from .v8_agent_experiment import AGENT_VERSION, LABELS
from . import v81_agent_experiment as v81, v82_agent_experiment as v82

def title(conf):
    if conf['method']=='baseline': return 'Direct VLM'
    if conf['method']=='enhanced_baseline': return TITLES.get(conf.get('baseline_variant'),conf.get('baseline_variant','增强 Baseline'))
    return (v82.LABELS if conf.get('prompt_version')==v82.AGENT_VERSION else v81.LABELS if conf.get('prompt_version')==v81.AGENT_VERSION else LABELS).get(conf.get('ablation'),'Agent')

def catalog():
    entries=[]; original=cohort.archive()['samples']
    for path in (OUT/'runs').glob('*/config.json'):
        try:
            conf=v7.load_json(path)
            method=conf.get('method')
            if not (method in ('baseline','enhanced_baseline') or (method=='multi_agent' and conf.get('prompt_version') in (AGENT_VERSION,v81.AGENT_VERSION,v82.AGENT_VERSION) and conf.get('v8_stage_run_id'))): continue
            if conf.get('input_mode') not in v7.INPUT_MODES or not all(conf.get(k) for k in v7.BASE_KEYS): continue
            samples=sm.samples_for(conf['sample_set_id'])
            if not cohort.equivalent(samples,original): continue
            expected={s['image_id']:s for s in samples}
            if sorted(conf['image_ids'])!=sorted(expected): continue
            pred=path.parent/'predictions.jsonl'
            if not pred.is_file(): continue
            records=read_jsonl(pred)
            for r in records:
                s=expected.get(r.get('image_id'))
                if s is None or v7.identity(r)!=v7.identity(s) or not v7.same_input_text(r,s,conf['input_mode']):
                    raise ValueError('预测与冻结样本不一致')
                if r.get('status')=='ok' and any(r.get(k)!=conf[k] for k in v7.BASE_KEYS): raise ValueError('预测配置不一致')
                if r.get('status')=='ok' and method=='enhanced_baseline' and r.get('baseline_variant')!=conf.get('baseline_variant'): raise ValueError('增强方法不一致')
                if r.get('status')=='ok' and method=='multi_agent' and r.get('ablation')!=conf.get('ablation'): raise ValueError('消融配置不一致')
            idx,_=v7.index_records(records)
            valid=[r for i,r in idx.items() if state(r,expected[i]) in ('correct','wrong')]
            full=full_metrics(records,samples)
            text_key=v7.digest([v7.context_input_sha256(expected[i]) for i in sorted(expected)]) if conf['input_mode']=='context_aware' else ''
            entries.append(dict(name=path.parent.name,folder=path.parent,config=conf,samples=samples,expected=expected,rows={r['image_id']:r for r in valid},full=full,overall=evaluate(valid)['overall'],text_key=text_key,modified=pred.stat().st_mtime_ns))
        except (OSError,ValueError,KeyError,TypeError,AttributeError): continue
    return sorted(entries,key=lambda x:(-x['modified'],x['name']))

def baselines(entries):
    return [e for e in entries if e['config']['method'] in ('baseline','enhanced_baseline')]

def latest_methods(entries):
    """Most recent complete result, never highest accuracy, per configuration."""
    chosen={}
    for e in entries:
        c=e['config']; key=(c['method'],c.get('baseline_variant'),c['provider'],c['model'],c['input_mode'],c['prompt_hash'],e['text_key'])
        old=chosen.get(key)
        if old is None or (e['full']['valid']==160 and old['full']['valid']!=160): chosen[key]=e
    return list(chosen.values())

def comparable(a,b):
    return a['config']['input_mode']==b['config']['input_mode'] and a['text_key']==b['text_key'] and cohort.equivalent(a['samples'],b['samples'])

def paired(a,b):
    if not comparable(a,b): raise ValueError('输入模式、文本版本或固定图片不一致')
    ids=set(a['rows']) & set(b['rows'])
    fixed=sum(a['rows'][i]['prediction']==a['rows'][i]['label'] and b['rows'][i]['prediction']!=b['rows'][i]['label'] for i in ids)
    regressed=sum(a['rows'][i]['prediction']!=a['rows'][i]['label'] and b['rows'][i]['prediction']==b['rows'][i]['label'] for i in ids)
    return dict(common=len(ids),fixed=fixed,regressed=regressed,p=mcnemar(fixed,regressed))

# Representative results for the configurable Agent page; do not include
# intermediate ablations unless they are a selectable evidence configuration.
def agent_setting(conf):
    if conf.get('method')!='multi_agent':return None
    v,k=conf.get('prompt_version'),conf.get('ablation')
    if v==AGENT_VERSION and k=='full':return 'v8'
    if v==v81.AGENT_VERSION and k=='full':return 'v81'
    if v==v82.AGENT_VERSION:
        return {'full':'v82_on','no_human_evidence':'v82_off','no_annotation_focus':'v82_rubric'}.get(k)
    return None

AGENT_SETTING_LABELS={'v8':'V8 历史原版','v81':'V8.1 原版','v82_off':'V8.2 · 人工证据关闭',
                      'v82_on':'V8.2 · 人工证据开启','v82_rubric':'V8.2 · 仅七类规则'}

def same_agent_context(a,b):
    """Comparable descriptive results: identical model, cohort and text inputs."""
    ca,cb=a['config'],b['config']
    return comparable(a,b) and all(ca.get(k)==cb.get(k) for k in ('provider','model','v8_schema')) and \
        (ca.get('evaluation_audit') or {}).get('mode')==(cb.get('evaluation_audit') or {}).get('mode')

def version_overview(entries,reference):
    """One selected/latest complete run per version/setting, never highest score."""
    candidates=sorted((e for e in entries if agent_setting(e['config']) and same_agent_context(e,reference)),
                      key=lambda e:(e['full']['valid']!=len(e['samples']),-e['modified'],e['name']))
    chosen={}
    for e in candidates:chosen.setdefault(agent_setting(e['config']),e)
    key=agent_setting(reference['config'])
    if key:chosen[key]=reference
    return [chosen[k] for k in AGENT_SETTING_LABELS if k in chosen]

def _checked_evidence_pair(on,off):
    """Only the two V8.2 variants inside an identical collected batch can
    constitute the main controlled human-evidence contrast."""
    a,b=on['config'],off['config']
    if agent_setting(a)!='v82_on' or agent_setting(b)!='v82_off' or not same_agent_context(on,off):
        return False
    if any(not a.get(k) or a[k]!=b.get(k) for k in
           ('v82_stage_run_id','v8_bundle_sha256','sample_set_id','prompt_hash','v8_baseline_run','human_evidence_profile_sha256','v8_schema')):
        return False
    if a.get('threshold')!=b.get('threshold') or a.get('v8_frozen_model_sha256')!=b.get('v8_frozen_model_sha256'):
        return False
    if not (a.get('evaluation_audit') or {}).get('mode'):return False
    expected=set(on['expected'])
    if set(off['expected'])!=expected or set(on['rows'])!=expected or set(off['rows'])!=expected:return False
    for i in expected:
        x,y=on['rows'][i],off['rows'][i]
        if x.get('fold')!=y.get('fold') or 'v7_anchor_score' not in x or x['v7_anchor_score']!=y.get('v7_anchor_score'):
            return False
        if x.get('agent_trace',{}).get('human_evidence',{}).get('enabled') is not True or y.get('agent_trace',{}).get('human_evidence',{}).get('enabled') is not False:
            return False
    return True

def human_evidence_pairs(entries,reference=None):
    """Return complete, audited same-batch pairs, newest first. No model calls."""
    full=[e for e in entries if agent_setting(e['config'])=='v82_on']
    off=[e for e in entries if agent_setting(e['config'])=='v82_off']
    pairs=[]
    for a in full:
        if reference is not None and not same_agent_context(a,reference):continue
        for b in off:
            if _checked_evidence_pair(a,b):pairs.append((a,b))
    return sorted(pairs,key=lambda p:(reference is not None and reference['name'] not in (p[0]['name'],p[1]['name']),-max(x['modified'] for x in p),p[0]['name']))

EFFECT_METRICS=(('accuracy','Accuracy'),('macro_f1','Macro F1'),('balanced_accuracy','Balanced Acc'),
                ('ai_recall','AI Recall'),('human_fpr','Human FPR'),('coverage','Coverage'),('auroc','AUROC'))

def evidence_effect(on,off):
    """Compute the signed metric delta, exact paired corrections, conditional
    paper-cluster bootstrap CI, and logical cost from existing saved predictions."""
    if not _checked_evidence_pair(on,off):raise ValueError('必须使用同批 V8.2 完整开启/关闭人工证据结果')
    n=len(on['samples'])
    ids=sorted(on['expected'])
    a=[off['rows'][i] for i in ids];b=[on['rows'][i] for i in ids]
    groups=v7.group_ids([on['expected'][i] for i in ids])
    pair=v7.comparison(a,b,groups)
    changed=sum(x['prediction']!=y['prediction'] for x,y in zip(a,b))
    metrics={}
    for key,_ in EFFECT_METRICS:
        source='overall' if key=='auroc' else 'full'
        x,y=off[source].get(key),on[source].get(key)
        metrics[key]={'off':x,'on':y,'delta':y-x if x is not None and y is not None else None}
    per_class={}
    for label,name in ((1,'AI'),(0,'Human')):
        xx=[(x,y) for x,y in zip(a,b) if x['label']==label]
        per_class[name]={'fixed':sum(x['prediction']!=label and y['prediction']==label for x,y in xx),
                         'regressed':sum(x['prediction']==label and y['prediction']!=label for x,y in xx)}
    def costs(rows):
        out={}
        for key in ('api_calls','optional_tool_calls','prompt_tokens','completion_tokens','review_calls'):
            vals=[r.get(key) for r in rows]
            out[key]=sum(vals) if all(isinstance(v,(int,float)) for v in vals) else None
        out['review_rate']=sum(r['review_calls']>0 for r in rows)/n if out['review_calls'] is not None else None
        return out
    ca,cb=costs(a),costs(b)
    cost={k:{'off':x,'on':cb[k],'delta':cb[k]-x if x is not None and cb[k] is not None else None} for k,x in ca.items()}
    return {'metrics':metrics,'paired':pair,'changed_predictions':changed,'n':n,'per_class':per_class,'cost':cost,
            'off_run':off['name'],'on_run':on['name'],'stage':on['config']['v82_stage_run_id']}
