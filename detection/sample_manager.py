"""Immutable, content-addressed evaluation manifests shared by all runners."""
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from .benchmark import OUT, select_samples, stratum, ROOT

SET_DIR = OUT / 'sample_sets'
STRATEGIES = ('paired_balanced_stratified', 'balanced_stratified', 'full')
FIELDS = ('image_id','dataset','label','label_basis','candidate_id','paper_id',
          'image_path','venue','year','figure_no','caption','context','generator','mode','split','prompt')

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()

def image_sha256(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def index_rows(rows):
    index = {}
    for row in rows:
        key = str(row.get('image_id') or '')
        if not key or key in index or row.get('label') not in (0,1):
            raise ValueError(f'缺少/重复 Image ID 或标签无效: {key}')
        index[key] = row
    return index

def stratified(rows, n, seed):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in sorted(rows, key=lambda r: str(r['image_id'])):
        buckets[stratum(row)].append(row)
    keys = sorted(buckets)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(buckets[key])
    result = []
    while len(result) < n:
        for key in keys:
            if buckets[key] and len(result) < n:
                result.append(buckets[key].pop())
    return result

def choose(rows, strategy, human=80, ai=80, seed=42):
    rows = list(index_rows(rows).values())
    if strategy not in STRATEGIES:
        raise ValueError('未知样本策略')
    if strategy == 'full':
        return sorted(rows, key=lambda r: str(r['image_id']))
    if human < 1 or ai < 1:
        raise ValueError('每类至少 1 张')
    hs = [r for r in rows if r['label'] == 0]
    ais = [r for r in rows if r['label'] == 1]
    if strategy == 'balanced_stratified':
        if len(hs) < human or len(ais) < ai:
            raise ValueError(f'样本不足：Human {len(hs)}/{human}，AI {len(ais)}/{ai}')
        return stratified(hs, human, seed) + stratified(ais, ai, seed+1)
    if human != ai:
        raise ValueError('配对抽样要求 Human 与 AI 数量相同')
    # Choose candidate pairs without replacement; balance the AI joint strata
    # among selected candidates, using the existing constrained allocator.
    pairs = select_samples([{**r, 'split':'dev'} for r in rows], 'dev', True, seed, 0)
    if len(pairs)//2 < human:
        raise ValueError(f'原图/生成图配对不足：{len(pairs)//2}/{human}')
    chosen_ai = stratified([r for r in pairs if r['label']==1], ai, seed)
    source = {str(r['image_id']):r for r in rows}
    human_by_candidate = {str(r['candidate_id']):r for r in pairs if r['label']==0}
    return [source[str(r['image_id'])] for a in chosen_ai
            for r in (human_by_candidate[str(a['candidate_id'])], a)]

def freeze(rows, strategy, human=80, ai=80, seed=42, source='A'):
    selected = choose(rows, strategy, human, ai, seed)
    if not selected:
        raise ValueError('样本集为空')
    samples = []
    for row in sorted(selected, key=lambda r: str(r['image_id'])):
        if row.get('dataset') != source:
            raise ValueError('不能混合 Dataset A/B')
        clean = {k:row[k] for k in FIELDS if k in row}
        clean['image_id'] = str(clean['image_id'])
        p = Path(clean['image_path'])
        if not p.is_absolute(): p = ROOT / p
        clean['image_path'] = str(p.resolve())
        clean['image_sha256'] = image_sha256(clean['image_path'])
        samples.append(clean)
    payload = dict(version=1, strategy=strategy, seed=seed, source=source, samples=samples)
    sid = 'set_' + digest(payload)
    obj = dict(payload, sample_set_id=sid)
    SET_DIR.mkdir(parents=True, exist_ok=True)
    path = SET_DIR / (sid + '.json')
    if not path.exists():
        # Exclusive create prevents overwriting a frozen manifest.
        try:
            with path.open('x', encoding='utf-8') as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)
        except FileExistsError:
            pass
    return load(sid)

def load(sid, verify=False):
    if not isinstance(sid,str) or not re.fullmatch(r'set_[a-f0-9]{64}',sid):
        raise ValueError('无效样本集 ID')
    obj = json.loads((SET_DIR / (sid+'.json')).read_text(encoding='utf-8'))
    if obj.get('sample_set_id') != sid or 'set_'+digest({k:v for k,v in obj.items() if k!='sample_set_id'}) != sid:
        raise ValueError('冻结清单已被修改')
    index_rows(obj['samples'])
    if verify:
        for r in obj['samples']:
            if image_sha256(r['image_path']) != r['image_sha256']:
                raise ValueError(f"冻结图片内容已变化：{r['image_id']}，请创建新样本集")
    return obj

def samples_for(sid, verify=False):
    return [{**r,'sample_set_id':sid} for r in load(sid,verify)['samples']]

def require_frozen(samples):
    ids = {r.get('sample_set_id') for r in samples}
    if len(ids)!=1 or None in ids:
        raise ValueError('必须使用一个已冻结样本集')
    sid = next(iter(ids))
    expected = samples_for(sid, verify=True)
    if index_rows(samples) != index_rows(expected):
        raise ValueError('禁止对冻结样本集进行二次抽样或修改')
    return sid, expected

def validate_row_image(row):
    if image_sha256(row['image_path']) != row['image_sha256']:
        raise ValueError('运行期间图片内容变化：'+row['image_id'])

def list_sets():
    return sorted(p.stem for p in SET_DIR.glob('set_*.json'))

def active_id():
    p = SET_DIR/'active.txt'
    return p.read_text(encoding='utf-8').strip() if p.exists() else None

def activate(sid):
    load(sid)
    SET_DIR.mkdir(parents=True,exist_ok=True)
    (SET_DIR/'active.txt').write_text(sid,encoding='utf-8')
