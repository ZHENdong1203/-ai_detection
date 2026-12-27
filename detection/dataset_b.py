"""Build and validate the independent expert-reference Dataset B."""
from __future__ import annotations
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath

from .benchmark import ROOT

B_DIR = ROOT / 'data' / 'dataset_b'
EXPECTED = 300
REFERENCE_BASIS = 'expert_suspicion_ai_generated_or_edited'


def read_lines(path):
    # splitlines() incorrectly splits Unicode line separators inside JSON strings.
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def review_id(candidate_id):
    return hashlib.sha256(candidate_id.encode('utf-8')).hexdigest()[:16]


def _index(rows, key):
    result = {}
    for row in rows:
        value = str(row.get(key) or '').strip()
        if not value or value in result:
            raise ValueError(f'重复或缺失 {key}: {value}')
        result[value] = row
    return result


def _clean_text(value):
    # Preserve text but normalize physical/unicode line boundaries for legacy JSONL readers.
    return '\n'.join(str(value or '').splitlines())


def build_manifest(raw_dir, expected=EXPECTED):
    """Join expert reviews with original candidates; never guess missing identity."""
    raw_dir = Path(raw_dir)
    candidates = _index(read_lines(raw_dir/'candidates.jsonl'), 'candidate_id')
    paper_rows = read_lines(raw_dir/'papers.jsonl')
    papers = {}
    for paper in paper_rows:
        pid = str(paper.get('paper_id') or '')
        if not pid:
            raise ValueError('paper_id 缺失')
        if pid in papers and any(papers[pid].get(k) != paper.get(k) for k in ('year','venue','title','paper_url')):
            raise ValueError('同一论文编号存在来源冲突: '+pid)
        papers[pid] = paper
    latest = {str(r['candidate_id']): r for r in read_lines(raw_dir/'original_figure_reviews.jsonl')}
    by_review = {}
    for cid, candidate in candidates.items():
        rid = review_id(cid)
        if rid in by_review:
            raise ValueError('复审编号哈希冲突: '+rid)
        by_review[rid] = candidate
    with (raw_dir/'expert_reviews_v5.csv').open(encoding='utf-8-sig', newline='') as f:
        expert = _index(list(csv.DictReader(f)), '复审编号')
    if len(expert) != expected:
        raise ValueError(f'专家标注数量 {len(expert)} 不等于要求的 {expected}')
    manifest, audit_rows = [], []
    for rid, review in expert.items():
        c = by_review.get(rid)
        if c is None:
            raise ValueError('复审编号无法关联候选图: '+rid)
        cid = c['candidate_id']
        p = papers.get(str(c['paper_id']))
        if p is None or int(p['year']) not in (2024, 2025) or int(p['year']) != int(c['year']):
            raise ValueError('来源论文缺失或年份不符合要求: '+cid)
        if latest.get(cid, {}).get('status') != '通过':
            raise ValueError('候选图最近一次初审非通过: '+cid)
        answer = str(review.get('是否疑似AI生成或编辑') or '').strip()
        if answer not in ('是','否'):
            raise ValueError('专家参考标签无效: '+rid)
        filename = PurePosixPath(str(c['image_path']).replace('\\','/')).name
        if not filename:
            raise ValueError('缺少图片文件名: '+cid)
        label = int(answer == '是')
        row = {'image_id': 'b_'+rid, 'dataset':'B', 'label':label, 'label_basis':REFERENCE_BASIS,
               'candidate_id':cid, 'paper_id':str(c['paper_id']), 'image_path':'images/'+filename,
               'venue':c['venue'], 'year':int(c['year']), 'figure_no':c.get('figure_no'),
               'caption':_clean_text(c.get('caption')), 'context':_clean_text(c.get('method_context')),
               'generator':None, 'mode':None, 'split':'external_test'}
        manifest.append(row)
        audit_rows.append({'review_id':rid,'image_id':row['image_id'],'candidate_id':cid,'paper_id':row['paper_id'],
                           'source_image_path':str(c['image_path']).replace('\\','/'),'image_file':filename,
                           'year':row['year'],'venue':row['venue'],'reference_label':label,
                           'review_status':review.get('标注状态'),'confidence':review.get('置信度'),
                           'expert_id':review.get('专家编号'),'paper_url':p.get('paper_url')})
    if len({r['image_path'] for r in manifest})!=expected:
        raise ValueError('图片文件名重复，不能使用平铺目录。')
    audit={'expected':expected,'duplicate_paper_records':len(paper_rows)-len(papers),'matched':len(manifest),'unique_papers':len({r['paper_id'] for r in manifest}),
           'labels':dict(Counter(str(r['label']) for r in manifest)),
           'years':dict(Counter(str(r['year']) for r in manifest)),
           'venues':dict(Counter(r['venue'] for r in manifest)),
           'review_status':dict(Counter(str(r['review_status']) for r in audit_rows)),
           'caption_count':sum(bool(r['caption'].strip()) for r in manifest),
           'context_count':sum(bool(r['context'].strip()) for r in manifest),
           'context_source':'candidates.jsonl: method_context (as supplied, not independently verified)',
           'reference_note':'Expert suspicion of AI generation or editing, not independently verified provenance.',
           'images_verified':False}
    return manifest, audit_rows, audit


def write_manifest(raw_dir, output_dir=B_DIR, expected=EXPECTED):
    rows, mapping, audit = build_manifest(raw_dir, expected)
    folder = Path(output_dir)
    folder.mkdir(parents=True,exist_ok=True)
    payloads = {
        'labels.jsonl': ''.join(json.dumps(r,ensure_ascii=True)+'\n' for r in rows),
        'source_audit.json': json.dumps(audit,ensure_ascii=False,indent=2)+'\n',
    }
    import io
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(mapping[0]))
    writer.writeheader();writer.writerows(mapping)
    payloads['source_mapping.csv']=stream.getvalue()
    # Reject differing files rather than overwrite a previously frozen/reference cohort.
    for name,content in payloads.items():
        p=folder/name
        if p.exists() and p.read_text(encoding='utf-8-sig').replace('\r\n','\n')!=content.replace('\r\n','\n'):
            raise FileExistsError(f'拒绝覆盖现有不同文件 {p}，请使用新目录。')
    for name,content in payloads.items():
        p=folder/name
        if not p.exists():
            p.write_text(content,encoding='utf-8')
    return audit


def load_manifest(path=None, expected=EXPECTED):
    path=Path(path or B_DIR/'labels.jsonl')
    rows=read_lines(path)
    if len(rows)!=expected or len(_index(rows,'image_id'))!=expected:
        raise ValueError(f'Dataset B 必须包含 {expected} 个独立样本')
    if len(_index(rows,'candidate_id'))!=expected or len(_index(rows,'image_path'))!=expected:
        raise ValueError('重复候选图或图片路径')
    for r in rows:
        if (r.get('dataset')!='B' or r.get('label') not in (0,1) or
                r.get('label_basis')!=REFERENCE_BASIS or not r.get('paper_id') or
                str(r['paper_id']).startswith('b_unknown_') or r['image_id']!='b_'+review_id(r['candidate_id'])):
            raise ValueError('Dataset B 样本身份/标签不符合清单协议: '+r.get('image_id',''))
    if {r['label'] for r in rows}!={0,1}:
        raise ValueError('Dataset B 必须包含两个参考类别')
    return rows


def resolve_images(rows, image_dir):
    """Use exact original basenames; do not fuzzy-match or silently skip any image."""
    image_dir=Path(image_dir).expanduser()
    resolved=[];missing=[]
    for r in rows:
        name=PurePosixPath(r['image_path'].replace('\\','/')).name
        path=image_dir/name
        if not path.is_file():
            missing.append(name)
        else:
            resolved.append({**r,'image_path':str(path.resolve())})
    return resolved, missing


def freeze_all(rows, image_dir):
    from PIL import Image
    from . import sample_manager as sm
    resolved, missing=resolve_images(rows,image_dir)
    if missing:
        raise FileNotFoundError(f'缺少 {len(missing)} 张图，例如：'+', '.join(missing[:5]))
    for r in resolved:
        try:
            with Image.open(r['image_path']) as im: im.verify()
        except Exception as exc:
            raise ValueError('图片无法解码: '+r['image_id']) from exc
    if len({sm.image_sha256(r['image_path']) for r in resolved})!=len(resolved):
        raise ValueError('Dataset B 存在字节完全相同的图片；请核实原始数据后明确处理，禁止静默去重。')
    frozen=sm.freeze(resolved,'full',source='B')
    samples=sm.samples_for(frozen['sample_set_id'],verify=True)
    return samples


def main():
    import argparse
    p=argparse.ArgumentParser(description='Build Dataset B expert-reference metadata')
    p.add_argument('--raw-dir',default=str(B_DIR/'raw'))
    p.add_argument('--output-dir',default=str(B_DIR))
    args=p.parse_args()
    print(json.dumps(write_manifest(args.raw_dir,args.output_dir),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
