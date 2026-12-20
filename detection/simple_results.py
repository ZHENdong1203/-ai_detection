"""Read-only catalog and paired comparisons for the fixed 160-image experiment."""
from . import fixed_cohort as cohort, sample_manager as sm, v7
from .benchmark import OUT, read_jsonl
from .experiment import evaluate
from .paired_evaluation import full_metrics, state, mcnemar
from .enhanced_baseline import TITLES
from .v8_agent_experiment import AGENT_VERSION, LABELS
from . import v81_agent_experiment as v81

def title(conf):
    if conf['method']=='baseline': return 'Direct VLM'
    if conf['method']=='enhanced_baseline': return TITLES.get(conf.get('baseline_variant'),conf.get('baseline_variant','增强 Baseline'))
    return (v81.LABELS if conf.get('prompt_version')==v81.AGENT_VERSION else LABELS).get(conf.get('ablation'),'Agent')

def catalog():
    entries=[]; original=cohort.archive()['samples']
    for path in (OUT/'runs').glob('*/config.json'):
        try:
            conf=v7.load_json(path)
            method=conf.get('method')
            if not (method in ('baseline','enhanced_baseline') or (method=='multi_agent' and conf.get('prompt_version') in (AGENT_VERSION,v81.AGENT_VERSION) and conf.get('v8_stage_run_id'))): continue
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
