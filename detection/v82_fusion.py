"""Nested group-isolated gating and regularized anchored residual fusion."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
from . import human_evidence_knowledge as knowledge
from . import v7,v8_fusion as old,v82_agent as ctrl,v8_tools

VERSION='v82_nested_human_evidence_fusion_v1'
NUMERIC_NAMES=old.NUMERIC_NAMES+('review.uncertainty','review.score_disagreement')
GROUPS=old.GROUPS
DESIGN_NAMES=NUMERIC_NAMES+tuple('available:'+g for g in GROUPS)
PROTOCOL={'version':VERSION,'controller':ctrl.PROTOCOL,'anchor':v7.TRAINING_PROTOCOL,'inner_folds':4,
          'numeric_features':list(NUMERIC_NAMES),'design_features':list(DESIGN_NAMES),'l2':old.L2,
          'max_logit_adjustment':old.MAX_DELTA,'standardized_clip':old.COVARIATE_CLIP,
          'train_anchor':'inner grouped cross-fit; outer test anchor fit outer train only',
          'gate':'per outer fold; training inner OOF, test outer fitted; blind review observations fold-invariant'}

def inner_anchor(x,y,groups,train,audit=None):
    """Outer holdout never enters the anchor fits used to gate residual-training samples."""
    train=np.asarray(train,dtype=int);p=np.empty(len(train));seen=np.zeros(len(train),bool)
    split=StratifiedGroupKFold(n_splits=PROTOCOL['inner_folds'],shuffle=True,random_state=v7.SEED)
    if len(set(groups[train]))<PROTOCOL['inner_folds']:raise ValueError('insufficient independent groups for nested gating')
    for a,b in split.split(x[train],y[train],groups[train]):
        if set(groups[train[a]])&set(groups[train[b]]) or set(y[train[a]])!={0,1}:raise ValueError('invalid inner split')
        p[b]=v7.predict_params(x[train[b]],v7.fit_params(x[train[a]],y[train[a]]));seen[b]=True
        if audit is not None:audit.append({'train_n':len(a),'gate_validation_n':len(b),'train_groups':len(set(groups[train[a]])),
                                          'gate_validation_groups':len(set(groups[train[b]])),'group_overlap':0})
    if not seen.all():raise ValueError('inner OOF incomplete')
    return p

def prepare(core,model=None):
    rows=v7.validate_bundle(core)
    x=v7.matrix(rows,v7.feature_names(core['schema'],'v7_fusion'))
    y=np.asarray([r['label'] for r in rows]);groups=v7.group_ids(rows)
    if model is not None:
        spec=model['core_model']['models']['v7_fusion']
        p=v7.predict_params(x,spec['parameters'])
        return {'rows':rows,'x':x,'y':y,'groups':groups,'folds':None,'audit':[],
                'rounds':[{'tr':np.array([],int),'te':np.arange(len(rows)),'train_anchor':np.array([]),'test_anchor':p,
                           'params':spec['parameters']}], 'freeze':None}
    _,splits,fold,audit=v7.development_splits(rows)
    rounds=[];outer_oof=np.zeros(len(rows))
    for fi,(tr,te) in enumerate(splits):
        if set(groups[tr])&set(groups[te]):raise ValueError('outer group overlap')
        params=v7.fit_params(x[tr],y[tr]);p=v7.predict_params(x[te],params)
        outer_oof[te]=p
        inner_audit=[]
        rounds.append({'tr':tr,'te':te,'train_anchor':inner_anchor(x,y,groups,tr,inner_audit),'test_anchor':p,'params':params})
        audit[fi]['inner_gate_folds']=inner_audit
    return {'rows':rows,'x':x,'y':y,'groups':groups,'folds':fold,'audit':audit,'rounds':rounds,'freeze':outer_oof}

def flags(outcome,variant,anchor):
    state=outcome['initial'][ctrl.branch(variant)]
    return ctrl.gate(outcome['item']['baseline_score'],float(anchor),ctrl.plan_requested(state),variant)

def required_reviews(prepared,outcomes,variants):
    """Union of candidates across train/test folds and final frozen fit. Gate mask is applied
    separately when fitting each fold; collecting a blind response does not enable it in sibling folds."""
    req={r['image_id']:set() for r in prepared['rows']}
    def include(indices,scores):
        for i,p in zip(indices,scores):
            iid=prepared['rows'][i]['image_id']
            for v in variants:
                if flags(outcomes[iid],v,p):req[iid].add(ctrl.branch(v))
    for fold in prepared['rounds']:
        include(fold['tr'],fold['train_anchor']);include(fold['te'],fold['test_anchor'])
    if prepared['freeze'] is not None:include(range(len(prepared['rows'])),prepared['freeze'])
    return req

def matrix(prepared,outcomes,variant,indices,scores):
    values=[];states=[]
    for i,p in zip(indices,scores):
        o=outcomes[prepared['rows'][i]['image_id']]
        state=ctrl.state_for(o,variant,flags(o,variant,p))
        f=ctrl.features(state,o['item']['baseline_score'])
        if set(f)!=set(NUMERIC_NAMES) or any(v is not None and (not np.isfinite(v) or not 0<=v<=1) for v in f.values()):raise ValueError('invalid V8.2 evidence')
        values.append([f[k] for k in NUMERIC_NAMES]);states.append(state)
    return np.asarray(values,dtype=float).reshape(-1,len(NUMERIC_NAMES)),states

def design(x,means,scales):
    present=~np.isnan(x)
    z=np.where(present,np.clip((x-np.asarray(means))/np.asarray(scales),-old.COVARIATE_CLIP,old.COVARIATE_CLIP),0.)
    masks=np.column_stack([present[:,[k.startswith(g+'.') for k in NUMERIC_NAMES]].any(axis=1).astype(float) for g in GROUPS])
    return np.column_stack([z,masks])

def fit(x,anchor,y):
    means,scales=old.normalization(x);z=design(x,means,scales);offset=old.logit(anchor)
    y=np.asarray(y,float)
    if set(y)!={0,1}:raise ValueError('residual needs both classes')
    w=np.where(y==1,len(y)/(2*y.sum()),len(y)/(2*(1-y).sum()))
    def objective(beta):
        a=offset+z@beta
        return float(np.mean(w*(np.logaddexp(0,a)-y*a))+.5*old.L2*(beta@beta)),z.T@(w*(expit(a)-y))/len(y)+old.L2*beta
    opt=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300})
    if not opt.success or not np.all(np.isfinite(opt.x)):raise ValueError('residual fitting failed: '+str(opt.message))
    return {'means':means,'scales':scales,'coef':opt.x.tolist()}

def validate_params(p):
    if len(p['means'])!=len(NUMERIC_NAMES) or len(p['scales'])!=len(NUMERIC_NAMES) or len(p['coef'])!=len(DESIGN_NAMES) or not all(np.all(np.isfinite(p[k])) for k in ('means','scales','coef')) or np.any(np.asarray(p['scales'])<=0):raise ValueError('invalid residual parameters')

def predict(x,anchor,p):
    validate_params(p);z=design(x,p['means'],p['scales']);contrib=z*np.asarray(p['coef'])
    d=np.clip(contrib.sum(axis=1),-old.MAX_DELTA,old.MAX_DELTA)
    score=np.where(np.any(z!=0,axis=1),expit(old.logit(anchor)+d),anchor)
    ex=[[{'feature':k,'design_value':float(z[i,j]),'logit_contribution_before_clip':float(contrib[i,j])} for j,k in enumerate(DESIGN_NAMES)] for i in range(len(z))]
    return score,d,ex

def evaluate(core,p,outcomes,variants,model=None):
    rows=p['rows'];n=len(rows);names=v7.feature_names(core['schema'],'v7_fusion')
    anchor=np.zeros(n);core_ex=[None]*n
    active=[v for v in variants if v!='v7']
    scores={v:np.zeros(n) for v in active};deltas={v:np.zeros(n) for v in active}
    explain={v:[None]*n for v in active};states={v:[None]*n for v in variants}
    for r in p['rounds']:
        tr,te=r['tr'],r['te'];anchor[te]=r['test_anchor']
        for i,e in zip(te,v7.explain_matrix(p['x'][te],r['params'],names)):core_ex[i]=e
        for v in variants:
            xt,st=matrix(p,outcomes,v,te,r['test_anchor'])
            for i,s in zip(te,st):states[v][i]=s
            if v=='v7':continue
            if model is None:
                xx,_=matrix(p,outcomes,v,tr,r['train_anchor'])
                residual=fit(xx,r['train_anchor'],p['y'][tr])
            else:residual=model['residual_models'][v]
            sc,d,ex=predict(xt,r['test_anchor'],residual)
            scores[v][te]=sc;deltas[v][te]=d
            for i,e in zip(te,ex):explain[v][i]=e
    pred=v7.baselines(rows)
    pred['v7']=old._pred(rows,anchor,'v7',p['folds'],anchor,core_expl=core_ex)
    for v in active:pred[v]=old._pred(rows,scores[v],v,p['folds'],anchor,deltas[v],explain[v],core_ex)
    # Report compatible with V8 UI; protocol/version and own trace are authoritative.
    combined={'core':core,'supplement':{v:{} for v in variants},'bundle_sha256':v7.digest({'core':core['bundle_sha256'],'protocol':PROTOCOL,'variants':list(variants)})}
    mode='development_nested_oof' if model is None else 'dataset_b_frozen_test'
    report=old.report(combined,pred,mode,p['audit'])
    report.update(version=VERSION,protocol=PROTOCOL,independent_claim_allowed=False if model is None else None,
                  limitations=['Nested grouped development OOF is not an independent test.','Blind review uses the same backbone, not an independent model.',
                    'Union cache may collect additional calls for training folds; compare logical held-out inference cost separately.',
                    'Thresholds are fixed engineering defaults, not performance guarantees.'])
    frozen=None
    if model is None:
        core_model=v7.fit_frozen(core);models={}
        for v in active:
            xx,_=matrix(p,outcomes,v,range(n),p['freeze'])
            models[v]=fit(xx,p['freeze'],p['y'])
        frozen={'version':VERSION,'protocol':PROTOCOL,'core_model':core_model,'residual_models':models,'training_sample_set_id':core['sample_set_id']}
        frozen={**frozen,'model_sha256':v7.digest(frozen)}
    return report,pred,states,frozen

def validate_target(samples,model,schema,base,variants):
    if model.get('version')!=VERSION or model.get('protocol')!=PROTOCOL or model.get('model_sha256')!=v7.digest({k:v for k,v in model.items() if k!='model_sha256'}):raise ValueError('invalid V8.2 frozen model')
    if not (set(variants)-{'v7'})<=set(model['residual_models']):raise ValueError('frozen model lacks ablation variants')
    for v in set(variants)-{'v7'}:validate_params(model['residual_models'][v])
    knowledge.validate(model['human_evidence_profile'],samples)
    if 'external_empirical' in model:
        from .external_empirical import validate_test
        validate_test(model,samples)
    v7.validate_frozen_target(samples,model['core_model'],schema,base,'actual_frozen_image_bytes')
