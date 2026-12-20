"""V7 quantitative evidence fusion, offline replay and frozen held-out evaluation.

Only explicitly whitelisted numeric pixel features and the matching-mode VLM
score enter the classifier. Caption/context are VLM inputs in context-aware mode
only; other metadata and labels remain for audit/training only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from .benchmark import read_jsonl
from .sample_manager import samples_for, validate_row_image
from .paired_evaluation import ai_score, full_metrics, mcnemar

VERSION = 'v7_quantitative_fusion_v1'
SEED, FOLDS, THRESHOLD = 42, 5, .5
NATIVE = 'native_flat_fill_v2'
CONTROLLED = 'normalized_768_multitool_v1'
SCHEMAS = (NATIVE, CONTROLLED)
VARIANTS = ('score_calibration', 'tool_only', 'v7_fusion')
CV_KEYS = ('eligible_fill_ratio', 'candidate_pixel_ratio',
           'candidates_per_megapixel_fill', 'flat_fill_residual_mean',
           'flat_fill_residual_p95')
EXTRA_KEYS = ('edge_density', 'high_frequency_ratio', 'local_edge_p90')
INPUT_MODES = ('image_only', 'context_aware')
BASE_KEYS = ('provider', 'model', 'input_mode', 'prompt_version', 'prompt_hash')
ID_KEYS = ('image_id', 'image_sha256', 'label', 'dataset', 'paper_id',
           'candidate_id', 'generator', 'mode', 'label_basis', 'sample_set_id')
HASH = re.compile('[0-9a-f]{64}')
TRAINING_PROTOCOL = {'algorithm':'logistic_regression', 'C':1.0,
                     'class_weight':'balanced', 'imputer':'median',
                     'scaler':'standard', 'threshold':THRESHOLD,
                     'seed':SEED, 'folds':FOLDS}

def stable_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def digest(value):
    return hashlib.sha256(stable_json(value).encode()).hexdigest()

def write_json(path, value, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError(f'拒绝覆盖不同实验/模型：{path}；请选择新目录')
        return
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     delete=False) as f:
        tmp = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    tmp.replace(path)

def identity(row):
    return {k:row.get(k) for k in ID_KEYS}

def context_text(row):
    """Normalize exactly like baseline.detect, keeping full text for strict cache matching."""
    return {k:str(row.get(k) or '') for k in ('caption','context')}

def context_input_sha256(row):
    return digest(context_text(row))

def same_input_text(a,b,mode):
    return mode!='context_aware' or context_text(a)==context_text(b)

def vlm_input(sample,mode):
    """Explicit allowlist; label, generator, source IDs and paths other than image_path are never submitted."""
    if mode not in INPUT_MODES:raise ValueError('未知输入模式')
    data={'image_path':sample['image_path']}
    if mode=='context_aware':data.update(context_text(sample))
    return data

def validate_identity(row):
    if not row.get('image_id') or not row.get('paper_id') or str(row['paper_id']).startswith('b_unknown_'):
        raise ValueError('缺少可信 Image ID / Paper ID（不能使用自动生成的 b_unknown_）')
    if not HASH.fullmatch(str(row.get('image_sha256',''))) or row.get('label') not in (0,1):
        raise ValueError(f"缺少有效 SHA256 / label：{row.get('image_id')}")
    if row.get('dataset') not in ('A','B') or not row.get('sample_set_id'):
        raise ValueError('缺少 Dataset A/B 或冻结样本集 ID')

def index_records(rows):
    """Reject conflicting identity; keep the latest successful append-only row."""
    result, counts = {}, Counter()
    for r in rows:
        validate_identity(r)
        i = str(r['image_id']); counts[i] += 1
        if i in result and (identity(result[i]) != identity(r) or not same_input_text(result[i],r,r.get('input_mode'))):
            raise ValueError(f'同一 Image ID 的标签/来源/哈希冲突：{i}')
        if r.get('status') == 'ok' or result.get(i,{}).get('status') != 'ok':
            result[i] = r
    return result, sum(n-1 for n in counts.values())

def open_run(folder, method):
    folder = Path(folder)
    conf = json.loads((folder/'config.json').read_text(encoding='utf-8-sig'))
    if conf.get('method') != method or conf.get('input_mode') not in INPUT_MODES:
        raise ValueError(f'{folder.name} 不是有效的 {method} 双输入模式实验')
    if not all(conf.get(k) for k in BASE_KEYS) or not conf.get('sample_set_id'):
        raise ValueError('历史实验缺少模型、Prompt 或样本集配置')
    ids = conf.get('image_ids')
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('实验 config 缺少唯一的完整 image_ids')
    idx, duplicates = index_records(read_jsonl(folder/'predictions.jsonl'))
    if set(ids) != set(idx):
        raise ValueError('预测记录与 config 的冻结 ID 不一致，禁止静默丢弃样本')
    for r in idx.values():
        for k in (*BASE_KEYS,'sample_set_id'):
            if r.get(k) != conf[k]:
                raise ValueError(f'实验配置/预测不匹配：{r["image_id"]} / {k}')
        if r.get('status') != 'ok':
            raise ValueError(f'存在未成功样本：{r["image_id"]}；请先在原实验续跑')
        if method == 'baseline' and (r.get('prediction') not in (0,1) or ai_score(r) is None or 'agent_trace' in r):
            raise ValueError('Baseline 缺少有效二分类结果/分数')
    return conf, idx, duplicates

def verify_manifest(conf, idx):
    samples = samples_for(conf['sample_set_id'], verify=True)
    expected = {r['image_id']:r for r in samples}
    if set(expected) != set(idx) or any(identity(expected[i]) != identity(idx[i]) or not same_input_text(expected[i],idx[i],conf['input_mode']) for i in idx):
        raise ValueError('历史结果与实际冻结清单不一致')
    return expected

def num(v, key):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) or v < 0:
        raise ValueError(f'数值特征无效：{key}')
    if key in ('eligible_fill_ratio','candidate_pixel_ratio','edge_density','high_frequency_ratio','local_edge_p90') and v > 1:
        raise ValueError(f'比例特征超出范围：{key}')
    return float(v)

def tool_features(raw, schema):
    if schema == NATIVE and raw.get('version') != 'flat_fill_v2':
        raise ValueError('V7 native 融合只接受 flat_fill_v2，不能混用旧版特征')
    if schema == CONTROLLED and raw.get('version') != CONTROLLED:
        raise ValueError('归一化特征 schema 不匹配')
    keys = CV_KEYS + (EXTRA_KEYS if schema == CONTROLLED else ())
    if any(k not in raw for k in keys):
        raise ValueError('缺少必要的工具输出字段')
    result = {k:num(raw[k],k) for k in keys}
    # Fixed, dimensionless transforms. No absolute size/count/filename/etc.
    for k, scale in [('candidate_pixel_ratio',1e6),('candidates_per_megapixel_fill',1)]:
        if result[k] is not None:
            result[k] = math.log1p(result[k]*scale)
    return result

def create_item(b, raw, schema, v6=None):
    score = ai_score(b)
    if score is None or b.get('prediction') not in (0,1):
        raise ValueError('需要有效 Baseline 分数')
    item = {**identity(b),'status':'ok','baseline_prediction':b['prediction'],
            'baseline_score':score,'features':tool_features(raw,schema)}
    if b.get('input_mode')=='context_aware':item['context_input_sha256']=context_input_sha256(b)
    if v6 is not None:
        item['v6_prediction'] = v6.get('prediction')
        item['v6_score'] = ai_score(v6)
    return item

def make_bundle(conf, rows, schema, source, verified, duplicates=None):
    rows = sorted(rows,key=lambda r:r['image_id'])
    obj = {'version':VERSION, 'schema':schema, 'source':source,
           'hash_verification':'actual_frozen_image_bytes' if verified else 'recorded_hashes_only',
           'baseline':{k:conf[k] for k in BASE_KEYS},
           'sample_set_id':conf['sample_set_id'], 'duplicates':duplicates or {},
           'rows':rows}
    obj['bundle_sha256']=digest(obj)
    validate_bundle(obj)
    return obj

def validate_bundle(bundle):
    if bundle.get('version') != VERSION or bundle.get('schema') not in SCHEMAS:
        raise ValueError('不支持的特征包版本')
    if not bundle.get('bundle_sha256') or bundle['bundle_sha256'] != digest({k:v for k,v in bundle.items() if k!='bundle_sha256'}):
        raise ValueError('特征包内容校验失败')
    if bundle.get('source') not in ('historical_replay','live_collection') or bundle.get('hash_verification') not in ('actual_frozen_image_bytes','recorded_hashes_only'):
        raise ValueError('特征包缺少来源审计')
    rows = bundle['rows']
    if len(rows) != len({r['image_id'] for r in rows}) or {r['label'] for r in rows} != {0,1} or len({r['dataset'] for r in rows}) != 1:
        raise ValueError('特征包必须包含同一数据集中的唯一 Image ID 和两个类别')
    if not all(bundle['baseline'].get(k) for k in BASE_KEYS) or bundle['baseline']['input_mode'] not in INPUT_MODES:
        raise ValueError('必须是明确的 image_only 或 context_aware Baseline 配置')
    schema = bundle['schema']
    names = set(CV_KEYS + (EXTRA_KEYS if schema == CONTROLLED else ()))
    for r in rows:
        validate_identity(r)
        if r['sample_set_id'] != bundle['sample_set_id'] or r['baseline_prediction'] not in (0,1) or not 0 <= r['baseline_score'] <= 1:
            raise ValueError('无效的 Baseline 数据')
        if bundle['baseline']['input_mode']=='context_aware' and not HASH.fullmatch(str(r.get('context_input_sha256',''))):
            raise ValueError('Caption-Context 特征包缺少输入文本哈希')
        if bundle['baseline']['input_mode']=='image_only' and 'context_input_sha256' in r:
            raise ValueError('Image Only 特征包不能混入 Caption-Context 特征记录')
        if set(r['features']) != names:
            raise ValueError('特征列不匹配')
        if any(x is not None and (not isinstance(x,(int,float)) or not math.isfinite(x)) for x in r['features'].values()):
            raise ValueError('特征存在非法值')
    return rows

def replay(baseline, v6, verify_images=False):
    """Zero API calls; V6 predictions are a comparator, never a fusion feature."""
    bc,b,bd = open_run(baseline,'baseline')
    ac,a,ad = open_run(v6,'multi_agent')
    if any(bc[k]!=ac[k] for k in ('provider','model','input_mode','sample_set_id')) or set(a)!=set(b):
        raise ValueError('Baseline/V6 必须使用相同模型、相同输入模式、完整冻结样本')
    if ac.get('prompt_version')!='five_role_v6':
        raise ValueError('只接受 V6 日志作为 native 工具证据来源')
    for i in b:
        if identity(b[i])!=identity(a[i]) or not same_input_text(b[i],a[i],bc['input_mode']):
            raise ValueError(f'配对标签/哈希/来源冲突：{i}')
    if verify_images:
        verify_manifest(bc,b)
        verify_manifest(ac,a)
    rows = [create_item(b[i],a[i]['agent_trace']['visual_preprocess'],NATIVE,a[i]) for i in b]
    return make_bundle(bc,rows,NATIVE,'historical_replay',verify_images,
                       {'baseline':bd,'v6':ad})

def collect(baseline, schema=NATIVE, progress=None, cache_dir=None):
    """Fresh local tools; reuse the existing single-call baseline output.
    Require manifest + actual file hash checks before and after each extraction.
    """
    from .v7_tools import extract
    bc,b,bd = open_run(baseline,'baseline')
    exp = verify_manifest(bc,b)
    rows = []
    cache = {}
    cache_file = None
    if cache_dir is not None:
        cache_dir=Path(cache_dir)
        signature={'version':VERSION,'schema':schema,'config':bc,
                   'baseline_rows_sha256':digest([{'id':identity(b[k]),'prediction':b[k]['prediction'],
                                                    'score':ai_score(b[k]),**({'context_input_sha256':context_input_sha256(b[k])} if bc['input_mode']=='context_aware' else {})} for k in sorted(b)])}
        write_json(cache_dir/'collection_config.json',signature,immutable=True)
        cache_file=cache_dir/'feature_checkpoint.jsonl'
        for item in read_jsonl(cache_file):
            key=item['image_id']
            if key not in b or identity(item)!=identity(b[key]) or (bc['input_mode']=='context_aware' and item.get('context_input_sha256')!=context_input_sha256(b[key])):
                raise ValueError('缓存特征来源与冻结样本不符')
            cache[key]=item
    for i,key in enumerate(sorted(b)):
        sample = exp[key]
        validate_row_image(sample)
        if key in cache:
            item=cache[key]
        else:
            raw = extract(sample['image_path'],schema)
            validate_row_image(sample)
            item=create_item(b[key],raw,schema)
            if cache_file:
                with cache_file.open('a',encoding='utf-8') as f:
                    f.write(stable_json(item)+'\n')
        rows.append(item)
        if progress:progress(i+1,len(b))
    return make_bundle(bc,rows,schema,'live_collection',True,{'baseline':bd})

def group_ids(rows):
    """Merge paper, source figure and byte-identical images across paper IDs."""
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    seen = {}
    for i,r in enumerate(rows):
        for k in ('paper_id','candidate_id','image_sha256'):
            v = r.get(k)
            if not v:continue
            key = (k,str(v))
            if key in seen:
                a,b = find(i),find(seen[key])
                if a!=b:parent[max(a,b)]=min(a,b)
            else:seen[key]=i
    # Use stable paper keys for sklearn fold assignment, preserving the single-paper
    # ordering of the archived experiment. Connected components can span papers.
    names={}
    for i,r in enumerate(rows):
        root=find(i);names[root]=min(names.get(root,str(r['paper_id'])),str(r['paper_id']))
    return np.array([names[find(i)] for i in range(len(rows))])

def feature_names(schema, variant):
    tools = CV_KEYS + (EXTRA_KEYS if schema==CONTROLLED else ())
    if variant == 'score_calibration':return ('baseline_score',)
    if variant == 'tool_only':return tools
    if variant == 'v7_fusion':return ('baseline_score',)+tools
    raise ValueError('Unknown variant')

def matrix(rows,names):
    return np.asarray([[r['baseline_score'] if n=='baseline_score' else r['features'][n]
                       for n in names] for r in rows],dtype=float)

def fit_params(x,y):
    if set(y)!={0,1}:raise ValueError('训练部分缺少类别')
    # Preserve all columns if all values are missing in a training fold.
    med = np.array([np.median(c[~np.isnan(c)]) if np.any(~np.isnan(c)) else 0. for c in x.T])
    clean = np.where(np.isnan(x),med,x)
    scaler = StandardScaler().fit(clean)
    model = LogisticRegression(C=1.,class_weight='balanced',max_iter=1000,random_state=SEED)
    model.fit(scaler.transform(clean),y)
    return {'median':med.tolist(),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),
            'coef':model.coef_[0].tolist(),'intercept':float(model.intercept_[0])}

def predict_params(x,params):
    clean=np.where(np.isnan(x),np.asarray(params['median']),x)
    z=(clean-np.asarray(params['mean']))/np.asarray(params['scale'])
    logit=z@np.asarray(params['coef'])+params['intercept']
    return 1/(1+np.exp(-np.clip(logit,-700,700)))

def prediction_rows(rows,scores,preds,variant,folds=None):
    return [{**identity(r),'status':'ok','prediction':None if p is None else int(p),
             'ai_score':None if s is None else float(s),
             'confidence':None if p is None or s is None else float(s if p else 1-s),
             'variant':variant,'fold':None if folds is None else int(folds[i])}
            for i,(r,s,p) in enumerate(zip(rows,scores,preds))]

def metrics(pred,rows):
    m=full_metrics(pred,rows)
    y=[r['label'] for r in pred];scores=[r.get('ai_score') for r in pred]
    if all(s is not None for s in scores):
        m['auroc']=float(roc_auc_score(y,scores))
        m['average_precision']=float(average_precision_score(y,scores))
    else:m.update(auroc=None,average_precision=None)
    m['tp']=sum(r['label']==1 and r['prediction']==1 for r in pred)
    m['tn']=sum(r['label']==0 and r['prediction']==0 for r in pred)
    m['fp']=sum(r['label']==0 and r['prediction']==1 for r in pred)
    m['fn']=sum(r['label']==1 and r['prediction']==0 for r in pred)
    m['ai_groups']={}
    for k in ('generator','mode'):
        for value in sorted({str(r.get(k)) for r in pred if r['label']==1}):
            ids={r['image_id'] for r in rows if r['label']==1 and str(r.get(k))==value}
            m['ai_groups'][f'{k}:{value}']={'n':len(ids),'recall':sum(r['image_id'] in ids and r['prediction']==1 for r in pred)/len(ids)}
    return m

def comparison(base,other,groups):
    a=np.array([r['prediction']==r['label'] for r in base],int)
    b=np.array([r['prediction']==r['label'] for r in other],int)
    fixed=int(np.sum((a==0)&(b==1)));regressed=int(np.sum((a==1)&(b==0)))
    delta=b-a; blocks=[delta[groups==g] for g in np.unique(groups)]
    rng=np.random.default_rng(SEED)
    counts=np.array([len(x) for x in blocks]);sums=np.array([x.sum() for x in blocks])
    draw=rng.integers(0,len(blocks),size=(2000,len(blocks)))
    diffs=sums[draw].sum(axis=1)/counts[draw].sum(axis=1)
    return {'accuracy_delta':float(delta.mean()),'fixed':fixed,'regressed':regressed,
            'both_correct':int(np.sum((a==1)&(b==1))),
            'both_not_correct':int(np.sum((a==0)&(b==0))),
            'mcnemar_exact_image_level_p':mcnemar(fixed,regressed),
            'paper_cluster_bootstrap_ci95':[float(v) for v in np.quantile(diffs,[.025,.975])],
            'note':'McNemar assumes independent pairs; clustered bootstrap resamples paper/source/hash blocks (exploratory, conditional on predictions).'}

def summarize(bundle, all_predictions, mode, fold_audit=None):
    rows=bundle['rows'];groups=group_ids(rows)
    base=all_predictions['baseline']
    return {'version':VERSION,'evaluation_mode':mode,'independent_claim_allowed':False if mode=='development_oof' else None,
            'source':bundle['source'],'schema':bundle['schema'],
            'sample_set_id':bundle['sample_set_id'],'bundle_sha256':bundle['bundle_sha256'],
            'hash_verification':bundle['hash_verification'],'baseline_config':bundle['baseline'],
            'protocol':TRAINING_PROTOCOL,'n':len(rows),'paper_groups':len(set(groups)),
            'class_counts':dict(Counter(str(r['label']) for r in rows)),
            'label_basis':dict(Counter(str(r.get('label_basis')) for r in rows)),
            'duplicates':bundle['duplicates'],'fold_audit':fold_audit or [],
            'metrics':{name:metrics(pred,rows) for name,pred in all_predictions.items()},
            'paired_vs_baseline':{name:comparison(base,pred,groups) for name,pred in all_predictions.items() if name!='baseline'},
            'paired_v7_vs_calibration':comparison(all_predictions['score_calibration'],all_predictions['v7_fusion'],groups),
            'paired_v7_vs_tool_only':comparison(all_predictions['tool_only'],all_predictions['v7_fusion'],groups),
            'limitations':['Dataset A OOF is method development, not an independent final test.',
                           'Native features may reflect acquisition/resolution differences. Controlled tool features alone do not remove VLM input confounds.',
                           'VLM score is self-reported, and fusion score is a ranking/classification score, not validated probability.',
                           'Label provenance and semantic duplicates must be reviewed independently.']}

def baselines(rows):
    result={'baseline':prediction_rows(rows,[r['baseline_score'] for r in rows],
                                     [r['baseline_prediction'] for r in rows],'baseline')}
    if all('v6_prediction' in r for r in rows):
        result['v6']=prediction_rows(rows,[r['v6_score'] for r in rows],
                                     [r['v6_prediction'] for r in rows],'v6')
    return result

def development_splits(rows):
    # Same source-group split before and after evidence collection.
    if any(r['dataset']!='A' for r in rows):
        raise ValueError('OOF 限 Dataset A 开发集；Dataset B 禁止拟合/调参')
    y=np.array([r['label'] for r in rows]);groups=group_ids(rows)
    if len(set(groups))<FOLDS:raise ValueError('不足 5 个独立论文/来源分组')
    splits=list(StratifiedGroupKFold(n_splits=FOLDS,shuffle=True,random_state=SEED).split(np.zeros(len(y)),y,groups))
    fold=np.full(len(y),-1); audit=[]
    for f,(tr,te) in enumerate(splits):
        if set(groups[tr])&set(groups[te]) or len(set(y[tr]))<2 or len(set(y[te]))<2 or np.any(fold[te]>=0):
            raise ValueError('折划分不满足类别或论文隔离要求')
        fold[te]=f
        audit.append({'fold':f,'train_n':len(tr),'test_n':len(te),
                      'train_groups':len(set(groups[tr])),'test_groups':len(set(groups[te])),
                      'group_overlap':0,'test_ai':int(y[te].sum()),
                      'test_ids':[rows[i]['image_id'] for i in te]})
    if np.any(fold<0):raise ValueError('OOF 未覆盖全样本')
    return y, splits, fold, audit

def explain_matrix(x, params, names):
    z=(np.where(np.isnan(x),np.asarray(params['median']),x)-np.asarray(params['mean']))/np.asarray(params['scale'])
    contributions=z*np.asarray(params['coef'])
    return [[{'feature':name,'value':None if np.isnan(x[i,j]) else float(x[i,j]),'imputed':bool(np.isnan(x[i,j])),
              'logit_contribution':float(contributions[i,j])} for j,name in enumerate(names)] for i in range(len(x))]

def oof(bundle):
    rows=validate_bundle(bundle)
    y,splits,fold,audit=development_splits(rows)
    pred=baselines(rows)
    for variant in VARIANTS:
        names=feature_names(bundle['schema'],variant)
        x=matrix(rows,names);p=np.zeros(len(y)); explanations=[None]*len(y)
        for tr,te in splits:
            params=fit_params(x[tr],y[tr])
            p[te]=predict_params(x[te],params)
            for i,e in zip(te,explain_matrix(x[te],params,names)):explanations[i]=e
        pred[variant]=prediction_rows(rows,p,p>=THRESHOLD,variant,fold)
        for r,e in zip(pred[variant],explanations):r['evidence_contributions']=e
    return summarize(bundle,pred,'development_oof',audit),pred

def fit_frozen(bundle):
    rows=validate_bundle(bundle)
    if any(r['dataset']!='A' for r in rows):
        raise ValueError('只能在 Dataset A 上冻结融合参数')
    y=np.array([r['label'] for r in rows])
    models={}
    for v in VARIANTS:
        names=feature_names(bundle['schema'],v)
        models[v]={'features':list(names),'parameters':fit_params(matrix(rows,names),y)}
    # JSON artifact (no untrusted pickle load or executable code).
    obj={'version':VERSION,'schema':bundle['schema'],'baseline':bundle['baseline'],
         'protocol':TRAINING_PROTOCOL,'training_bundle_sha256':bundle['bundle_sha256'],
         'training_sample_set_id':bundle['sample_set_id'],'hash_verification':bundle['hash_verification'],
         'training_sources':[{k:r.get(k) for k in ('image_id','image_sha256','paper_id','candidate_id')} for r in rows],
         'models':models}
    return {**obj,'model_sha256':digest(obj)}

def validate_frozen_target(rows,model,schema,baseline,hash_verification):
    if any(r['dataset']!='B' for r in rows):
        raise ValueError('严格测试只允许 Dataset B；A 请使用 OOF')
    if not model.get('model_sha256') or digest({k:v for k,v in model.items() if k!='model_sha256'})!=model['model_sha256']:
        raise ValueError('冻结模型完整性校验失败')
    if model['version']!=VERSION or model['protocol']!=TRAINING_PROTOCOL or model['schema']!=schema or model['baseline']!=baseline:
        raise ValueError('训练/测试特征版本、协议或 Baseline 模型不一致')
    if model['hash_verification']!='actual_frozen_image_bytes' or hash_verification!='actual_frozen_image_bytes':
        raise ValueError('严格测试要求训练和测试特征包均实际验证冻结图片 SHA256；历史日志仅记录哈希不够')
    for k in ('image_id','image_sha256','paper_id','candidate_id'):
        train={str(r[k]) for r in model['training_sources'] if r.get(k)}
        test={str(r[k]) for r in rows if r.get(k)}
        if train&test:raise ValueError(f'训练/测试发生 {k} 重叠：{len(train&test)}')

def test_frozen(bundle,model):
    rows=validate_bundle(bundle)
    validate_frozen_target(rows,model,bundle['schema'],bundle['baseline'],bundle['hash_verification'])
    pred=baselines(rows)
    for v in VARIANTS:
        spec=model['models'][v]
        if tuple(spec['features'])!=feature_names(bundle['schema'],v):
            raise ValueError('冻结特征列不匹配')
        x=matrix(rows,spec['features']);p=predict_params(x,spec['parameters'])
        pred[v]=prediction_rows(rows,p,p>=THRESHOLD,v)
        for r,e in zip(pred[v],explain_matrix(x,spec['parameters'],spec['features'])):r['evidence_contributions']=e
    report=summarize(bundle,pred,'dataset_b_frozen_test')
    report.update(model_sha256=model['model_sha256'],training_sample_set_id=model['training_sample_set_id'],
                  source_overlap={'image_id':0,'image_sha256':0,'paper_id':0,'candidate_id':0},
                  independent_claim_allowed=None,
                  independence_note='程序已通过记录的来源隔离检查；作者仍需确认 Dataset B 未用于模型选择，来源标签可靠、无语义近重复。')
    return report,pred

def predict_image(image_path, model, caption=None, context=None):
    """One-image operational prediction; no true label/source metadata is accepted.
    Requires the same provider/model/prompt as the training baseline.
    """
    from .baseline import detect, model_settings, PROMPT_VERSION, PROMPT_HASH
    from .v7_tools import extract
    path=Path(image_path)
    if not path.is_file():raise FileNotFoundError(path)
    if model.get('model_sha256')!=digest({k:v for k,v in model.items() if k!='model_sha256'}):
        raise ValueError('模型完整性校验失败')
    if model.get('version')!=VERSION or model.get('protocol')!=TRAINING_PROTOCOL:
        raise ValueError('模型/协议版本不匹配')
    cfg=model['baseline'];provider=cfg['provider']
    if (cfg['model']!=model_settings(provider)[2] or cfg['input_mode'] not in INPUT_MODES
        or cfg['prompt_version']!=PROMPT_VERSION or cfg['prompt_hash']!=PROMPT_HASH):
        raise ValueError('当前 .env 的模型或 Baseline Prompt 与冻结模型不同')
    mode=cfg['input_mode']
    if mode=='image_only' and (caption is not None or context is not None):
        raise ValueError('Image Only 模型不接受 caption/context，请选择匹配模型')
    if mode=='context_aware' and caption is None and context is None:
        raise ValueError('Caption-Context 模型需显式提供 caption 或 context')
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    b=detect(vlm_input({'image_path':str(path),'caption':caption,'context':context},mode),provider,mode)
    raw=extract(path,model['schema'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=before:
        raise ValueError('预测期间图片已被修改')
    item={'baseline_score':ai_score(b),'features':tool_features(raw,model['schema'])}
    if item['baseline_score'] is None:raise ValueError('Baseline 没有有效分数')
    spec=model['models']['v7_fusion']
    if tuple(spec['features'])!=feature_names(model['schema'],'v7_fusion'):raise ValueError('特征白名单不匹配')
    x=matrix([item],spec['features']);params=spec['parameters']
    score=float(predict_params(x,params)[0])
    z=(np.where(np.isnan(x[0]),params['median'],x[0])-np.asarray(params['mean']))/np.asarray(params['scale'])
    contributions=[{'feature':n,'value':None if np.isnan(x[0,i]) else float(x[0,i]),
                    'imputed':bool(np.isnan(x[0,i])),
                    'logit_contribution':float(z[i]*params['coef'][i])}
                   for i,n in enumerate(spec['features'])]
    contributions.sort(key=lambda x:abs(x['logit_contribution']),reverse=True)
    return {'version':VERSION,'input_mode':mode,'prediction':int(score>=THRESHOLD),'ai_score':score,
            'threshold':THRESHOLD,'baseline_prediction':b['prediction'],
            'baseline_score':item['baseline_score'],'baseline_reasoning':b.get('reasoning'),
            'features':item['features'],'tool_evidence':raw,'evidence_contributions':contributions,
            'model_sha256':model['model_sha256'],'image_sha256':before,
            'training_hash_verification':model['hash_verification'],
            'note':'贡献值为模型 logit 的加性项，不是因果证据；分数不是经过验证的概率。'}

def export_report(out,bundle,report,pred,freeze_model=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'bundle.json',bundle,immutable=True)
    write_json(out/'report.json',report,immutable=True)
    if freeze_model:write_json(out/'frozen_model.json',fit_frozen(bundle),immutable=True)
    fields=['image_id','paper_id','candidate_id','label','label_basis','image_sha256','variant','fold','prediction','ai_score','confidence']
    with (out/'paired_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for vals in pred.values():w.writerows(vals)
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['variant','n','accuracy','macro_f1','balanced_accuracy','ai_recall','human_recall','human_fpr','coverage','auroc','average_precision']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for name,m in report['metrics'].items():w.writerow({'variant':name,**m})
    return out

def run_development(bundle,out):
    report,pred=oof(bundle)
    export_report(out,bundle,report,pred,freeze_model=True)
    return report

def run_test(bundle,model,out):
    report,pred=test_frozen(bundle,model);export_report(out,bundle,report,pred)
    return report

def load_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    rp=sub.add_parser('replay',help='历史 V6 特征复用，0 API 调用，Dataset A OOF')
    rp.add_argument('--baseline',required=True);rp.add_argument('--v6',required=True)
    rp.add_argument('--verify-images',action='store_true');rp.add_argument('--out',required=True)
    cp=sub.add_parser('collect',help='使用冻结 Baseline 与实际图片采集新特征')
    cp.add_argument('--baseline',required=True);cp.add_argument('--schema',choices=SCHEMAS,default=NATIVE)
    cp.add_argument('--out',required=True)
    dp=sub.add_parser('develop',help='仅 A：分组交叉验证与冻结模型')
    dp.add_argument('--bundle',required=True);dp.add_argument('--out',required=True)
    tp=sub.add_parser('test',help='仅 B：冻结模型严格评估')
    tp.add_argument('--bundle',required=True);tp.add_argument('--model',required=True);tp.add_argument('--out',required=True)
    ip=sub.add_parser('predict',help='单图推理：一次 VLM + 本地量化工具 + 冻结融合')
    ip.add_argument('--image',required=True);ip.add_argument('--model',required=True);ip.add_argument('--out',required=True)
    ip.add_argument('--caption');ip.add_argument('--context')
    args=p.parse_args()
    if args.command=='replay':
        report=run_development(replay(args.baseline,args.v6,args.verify_images),args.out)
    elif args.command=='collect':
        bundle=collect(args.baseline,args.schema,lambda i,n:print(f'{i}/{n}',flush=True),cache_dir=args.out)
        path=Path(args.out)/'bundle.json';write_json(path,bundle,immutable=True)
        print(path);return
    elif args.command=='develop':
        report=run_development(load_json(args.bundle),args.out)
    elif args.command=='predict':
        result=predict_image(args.image,load_json(args.model),args.caption,args.context);write_json(args.out,result,immutable=True);print(result['prediction'],result['ai_score']);return
    else:
        report=run_test(load_json(args.bundle),load_json(args.model),args.out)
    for name,m in report['metrics'].items():print(name,{k:m[k] for k in ('accuracy','macro_f1','ai_recall','human_fpr','auroc','coverage')})

if __name__=='__main__':main()
