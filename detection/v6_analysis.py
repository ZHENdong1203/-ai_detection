"""Offline grouped OOF fusion. Never train on evaluation labels at inference."""
def features(row):
    t=row.get('agent_trace',{});out={}
    def flatten(obj,prefix):
        for k,v in obj.items():
            if isinstance(v,dict):flatten(v,prefix+k+'.')
            elif isinstance(v,(int,float)) and not isinstance(v,bool):out[prefix+k]=v
    flatten(t.get('visual_preprocess',{}),'cv.')
    for role in ('visual','structure','semantic'):
        out[role+'.count']=len(t.get(role,{}).get('observations',[]))
    for direction in ('ai','human','neutral'):
        ev=[e for e in t.get('decision_evidence',[]) if e.get('source_direction')==direction]
        out[direction+'.count']=len(ev);out[direction+'.strength']=sum(e.get('diagnostic_strength',0) for e in ev)
    if 'ai_score' in row:out['decision.score']=row['ai_score']
    return out

def grouped_oof(rows,kind='Logistic Regression'):
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score,f1_score,roc_auc_score
    if any(r.get('dataset')!='A' or not r.get('paper_id') for r in rows):raise ValueError('仅支持来源完整的 Dataset A 开发集')
    y=np.array([r['label'] for r in rows]);groups=[r['paper_id'] for r in rows];x=[features(r) for r in rows];p=np.zeros(len(y))
    for train,test in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,groups):
        if len(set(y[train]))<2:raise ValueError('训练折缺少类别')
        if kind=='XGBoost':
            from xgboost import XGBClassifier
            model=XGBClassifier(n_estimators=100,max_depth=3,random_state=42,n_jobs=1)
        else:model=LogisticRegression(max_iter=1000) if kind=='Logistic Regression' else RandomForestClassifier(n_estimators=200,max_depth=4,random_state=42)
        pipe=make_pipeline(DictVectorizer(sparse=False),SimpleImputer(),StandardScaler(),model)
        pipe.fit([x[i] for i in train],y[train]);p[test]=pipe.predict_proba([x[i] for i in test])[:,1]
    return {'Accuracy':accuracy_score(y,p>=.5),'Macro-F1':f1_score(y,p>=.5,average='macro'),'AUROC':roc_auc_score(y,p)}
