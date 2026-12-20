"""V8 bounded residual fusion with exact V7 anchor and group-isolated evaluation.
Only numeric selected tool measurements and the final optional review score may
adjust the V7 logit. No path, generator, text, label or agent rationale is a feature.
"""
from __future__ import annotations
from collections import Counter
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from . import v7, v8_agent, v8_tools

VERSION='v8_anchored_evidence_fusion_v1'
NUMERIC_NAMES=tuple(tool+'.'+k for tool,keys in v8_tools.TOOL_FIELDS.items() for k in keys)+('review.ai_score',)
GROUPS=tuple(v8_tools.TOOL_NAMES)+('review',)
DESIGN_NAMES=NUMERIC_NAMES+tuple('available:'+x for x in GROUPS)
L2=.15
MAX_DELTA=1.
COVARIATE_CLIP=3.
PROTOCOL={'version':VERSION,'v7_protocol':v7.TRAINING_PROTOCOL,'controller':v8_agent.PROTOCOL,
          'numeric_features':list(NUMERIC_NAMES),'availability_features':list(DESIGN_NAMES[len(NUMERIC_NAMES):]),
          'folds':v7.FOLDS,'seed':v7.SEED,'threshold':v7.THRESHOLD,
          'residual':'class_balanced_logistic_offset_no_intercept','l2':L2,
          'max_logit_adjustment':MAX_DELTA,'standardized_clip':COVARIATE_CLIP,
          'missing':'train_observed_mean_scale; unavailable -> zero centered feature and zero mask'}

def validate_features(features,variant):
    if set(features)!=set(NUMERIC_NAMES):
        raise ValueError('V8 动态特征列非法')
    for value in features.values():
        if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1):
            raise ValueError('V8 动态特征必须为 [0,1] 或 None')
    if variant=='v7' and any(v is not None for v in features.values()):
        raise ValueError('V7 对照不能使用补充证据')
    if variant in ('fixed_tools','no_reflection') and features['review.ai_score'] is not None:
        raise ValueError('关闭反思的实验不能带入反思分数')
    if variant in ('fixed_tools','no_planning'):
        if any(features[k] is not None for k in NUMERIC_NAMES if k.split('.')[0] not in (*v8_tools.FIXED_TOOLS,'review')):
            raise ValueError('关闭规划的实验不能获取非固定工具证据')
    return features

def bundle(core,supplement):
    obj={'version':VERSION,'protocol':PROTOCOL,'core':core,'supplement':supplement}
    obj['bundle_sha256']=v7.digest(obj)
    validate(obj)
    return obj

def validate(obj):
    if obj.get('version')!=VERSION or obj.get('protocol')!=PROTOCOL or obj.get('bundle_sha256')!=v7.digest({k:v for k,v in obj.items() if k!='bundle_sha256'}):
        raise ValueError('V8 特征包版本/完整性校验失败')
    rows=v7.validate_bundle(obj['core']);supp=obj['supplement']
    ids={r['image_id'] for r in rows}
    if 'v7' not in supp or not set(supp)<=set(v8_agent.ABLATIONS):
        raise ValueError('V8 特征包必须包含 V7 对照及有效实验组')
    for name,by_id in supp.items():
        if set(by_id)!=ids:raise ValueError('V8 动态特征包没有覆盖完整固定样本集')
        for values in by_id.values():validate_features(values,name)
    return rows

def raw_matrix(obj,variant):
    return np.asarray([[obj['supplement'][variant][r['image_id']][k] for k in NUMERIC_NAMES]
                       for r in obj['core']['rows']],dtype=float)

def normalization(x):
    means=[];scales=[]
    for col in x.T:
        seen=col[~np.isnan(col)]
        means.append(float(seen.mean()) if len(seen) else 0.)
        s=float(seen.std()) if len(seen) else 0.
        scales.append(max(s,1.e-6) if s>1.e-6 else 1.)
    return means,scales

def design(x,means,scales):
    present=~np.isnan(x)
    z=np.where(present,np.clip((x-np.asarray(means))/np.asarray(scales),-COVARIATE_CLIP,COVARIATE_CLIP),0.)
    masks=np.column_stack([present[:,[k.startswith(g+'.') for k in NUMERIC_NAMES]].any(axis=1).astype(float) for g in GROUPS])
    return np.column_stack([z,masks])

def logit(scores):
    s=np.clip(np.asarray(scores,dtype=float),1.e-8,1-1.e-8)
    return np.log(s)-np.log1p(-s)

def fit_residual(x,anchor,y):
    """Fit a regularized offset on training rows only. Fixed recipe, no hyperparameter search."""
    means,scales=normalization(x)
    z=design(x,means,scales)
    offset=logit(anchor)
    y=np.asarray(y,dtype=float)
    if set(y)!={0,1}:raise ValueError('V8 residual train fold requires both classes')
    w=np.where(y==1,len(y)/(2*np.sum(y)),len(y)/(2*np.sum(1-y)))
    def objective(beta):
        a=offset+z@beta
        loss=np.mean(w*(np.logaddexp(0,a)-y*a))+.5*L2*(beta@beta)
        grad=z.T@(w*(expit(a)-y))/len(y)+L2*beta
        return float(loss),grad
    opt=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300})
    if not opt.success or not np.all(np.isfinite(opt.x)):raise ValueError('V8 residual optimizer failed: '+str(opt.message))
    return {'means':means,'scales':scales,'coef':opt.x.tolist()}

def validate_residual_params(params):
    if (len(params['means'])!=len(NUMERIC_NAMES) or len(params['scales'])!=len(NUMERIC_NAMES) or
        len(params['coef'])!=len(DESIGN_NAMES) or not np.all(np.isfinite(params['coef'])) or
        not np.all(np.isfinite(params['means'])) or not np.all(np.isfinite(params['scales'])) or np.any(np.asarray(params['scales'])<=0)):
        raise ValueError('V8 residual frozen parameters invalid')

def residual_predict(x,anchor,params):
    validate_residual_params(params)
    z=design(x,params['means'],params['scales'])
    contributions=z*np.asarray(params['coef'])
    delta=np.clip(contributions.sum(axis=1),-MAX_DELTA,MAX_DELTA)
    adjusted=expit(logit(anchor)+delta)
    # Exact anchor on completely unavailable evidence; preserves V7 even at extreme scores.
    adjusted=np.where(np.any(z!=0,axis=1),adjusted,np.asarray(anchor))
    explanation=[[{'feature':name,'logit_contribution_before_clip':float(contributions[i,j]),
                   'design_value':float(z[i,j])} for j,name in enumerate(DESIGN_NAMES)] for i in range(len(z))]
    return adjusted,delta,explanation

def _pred(rows,scores,variant,folds,anchor,delta=None,expl=None,core_expl=None):
    out=v7.prediction_rows(rows,scores,np.asarray(scores)>=v7.THRESHOLD,variant,folds)
    for i,r in enumerate(out):
        r['v7_anchor_score']=float(anchor[i])
        r['residual_logit_adjustment']=float(delta[i]) if delta is not None else 0.
        r['residual_contributions']=expl[i] if expl is not None else []
        r['core_contributions']=core_expl[i] if core_expl is not None else []
    return out

def report(obj,pred,mode,fold_audit):
    rows=obj['core']['rows'];groups=v7.group_ids(rows)
    full=pred.get('full')
    return {'version':VERSION,'evaluation_mode':mode,'independent_claim_allowed':False if mode=='development_oof' else None,
            'sample_set_id':obj['core']['sample_set_id'],'bundle_sha256':obj['bundle_sha256'],
            'baseline_config':obj['core']['baseline'],'schema':obj['core']['schema'],'protocol':PROTOCOL,
            'hash_verification':obj['core']['hash_verification'],'n':len(rows),'paper_groups':len(set(groups)),
            'label_basis':dict(Counter(str(r.get('label_basis')) for r in rows)),'fold_audit':fold_audit,
            'metrics':{k:v7.metrics(v,rows) for k,v in pred.items()},
            'paired_vs_baseline':{k:v7.comparison(pred['baseline'],v,groups) for k,v in pred.items() if k!='baseline'},
            'paired_vs_v7':{k:v7.comparison(pred['v7'],v,groups) for k,v in pred.items() if k not in ('baseline','v7')},
            'paired_full_vs_ablation':{k:v7.comparison(v,full,groups) for k,v in pred.items() if full and k not in ('baseline','v7','full')},
            'limitations':['Dataset A OOF is development, not independent generalization.',
                           'Residual is regularized, bounded and uses an in-training-fold fitted V7 offset; no held-out-fold labels are used.',
                           'Review scores are self-reported, not calibrated. Model responses and tool decisions may vary.',
                           'The optional tools may reflect acquisition and rendering artifacts; inspect subgroup bias.',
                           'Independent Dataset B requires provenance and semantic duplicate review.']}

def oof(obj):
    rows=validate(obj)
    y,splits,fold,audit=v7.development_splits(rows)
    schema=obj['core']['schema']
    names=v7.feature_names(schema,'v7_fusion');x=v7.matrix(rows,names)
    anchor=np.zeros(len(rows));core_expl=[None]*len(rows)
    variants=[k for k in obj['supplement'] if k!='v7']
    scored={k:np.zeros(len(rows)) for k in variants};delta={k:np.zeros(len(rows)) for k in variants};explain={k:[None]*len(rows) for k in variants}
    matrices={k:raw_matrix(obj,k) for k in variants}
    for tr,te in splits:
        core=v7.fit_params(x[tr],y[tr])
        train_anchor=v7.predict_params(x[tr],core)
        test_anchor=v7.predict_params(x[te],core)
        anchor[te]=test_anchor
        for i,e in zip(te,v7.explain_matrix(x[te],core,names)):core_expl[i]=e
        for k in variants:
            p=fit_residual(matrices[k][tr],train_anchor,y[tr])
            sc,d,ex=residual_predict(matrices[k][te],test_anchor,p)
            scored[k][te]=sc;delta[k][te]=d
            for i,e in zip(te,ex):explain[k][i]=e
    pred=v7.baselines(rows)
    pred['v7']=_pred(rows,anchor,'v7',fold,anchor,core_expl=core_expl)
    for k in variants:pred[k]=_pred(rows,scored[k],k,fold,anchor,delta[k],explain[k],core_expl)
    return report(obj,pred,'development_oof',audit),pred

def fit_frozen(obj):
    rows=validate(obj)
    if any(r['dataset']!='A' for r in rows):raise ValueError('只能在 Dataset A 冻结 V8')
    core=v7.fit_frozen(obj['core'])
    schema=obj['core']['schema'];spec=core['models']['v7_fusion']
    x=v7.matrix(rows,spec['features']);y=np.asarray([r['label'] for r in rows])
    anchor=v7.predict_params(x,spec['parameters'])
    models={k:fit_residual(raw_matrix(obj,k),anchor,y) for k in obj['supplement'] if k!='v7'}
    frozen={'version':VERSION,'protocol':PROTOCOL,'core_model':core,'residual_models':models,
            'training_bundle_sha256':obj['bundle_sha256'],'training_sample_set_id':obj['core']['sample_set_id']}
    return {**frozen,'model_sha256':v7.digest(frozen)}

def validate_target(samples,model,schema,base,variants):
    if (model.get('model_sha256')!=v7.digest({k:v for k,v in model.items() if k!='model_sha256'})
        or model.get('version')!=VERSION or model.get('protocol')!=PROTOCOL):
        raise ValueError('V8 冻结模型版本、协议或哈希不匹配')
    if not (set(variants)-{'v7'})<=set(model['residual_models']):
        raise ValueError('冻结模型未训练全部所选 V8 消融组，请先在 Dataset A 跑相同消融')
    for name in set(variants)-{'v7'}:validate_residual_params(model['residual_models'][name])
    v7.validate_frozen_target(samples,model['core_model'],schema,base,'actual_frozen_image_bytes')

def test_frozen(obj,model):
    rows=validate(obj);core=obj['core']
    validate_target(rows,model,core['schema'],core['baseline'],obj['supplement'])
    spec=model['core_model']['models']['v7_fusion']
    if tuple(spec['features'])!=v7.feature_names(core['schema'],'v7_fusion'):raise ValueError('冻结 V7 核心特征不匹配')
    x=v7.matrix(rows,spec['features']);anchor=v7.predict_params(x,spec['parameters'])
    explanations=v7.explain_matrix(x,spec['parameters'],spec['features'])
    pred=v7.baselines(rows);pred['v7']=_pred(rows,anchor,'v7',None,anchor,core_expl=explanations)
    for k in obj['supplement']:
        if k=='v7':continue
        score,d,ex=residual_predict(raw_matrix(obj,k),anchor,model['residual_models'][k])
        pred[k]=_pred(rows,score,k,None,anchor,d,ex,explanations)
    r=report(obj,pred,'dataset_b_frozen_test',[])
    r.update(model_sha256=model['model_sha256'],training_sample_set_id=model['training_sample_set_id'],
             source_overlap={'image_id':0,'image_sha256':0,'paper_id':0,'candidate_id':0})
    return r,pred
