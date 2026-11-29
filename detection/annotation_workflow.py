"""Two-stage annotation storage, blinded task identifiers and CSV exports."""
import csv
import hashlib
import io
import json
import os
import tempfile
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from .benchmark import OUT

ROOT = OUT / 'annotation_v2'
_STORAGE_LOCK = threading.RLock()
CATEGORIES = {
    'V1': '文字与排版', 'V2': '布局与对齐', 'V3': '箭头与连接',
    'V4': '语义一致性', 'V5': '视觉风格', 'V6': '结构连贯性', 'V7': '渲染伪影',
}


def task_id(image_id, seed=42):
    return 'T-' + hashlib.sha256(f'{seed}|{image_id}'.encode()).hexdigest()[:12].upper()


def _file(kind):
    return ROOT / (kind + '.jsonl')


def records(kind):
    p = _file(kind)
    if not p.exists():
        return []
    out = {}
    for i, line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f'{p.name} line {i}: {exc}') from exc
        if r.get('record_id'):
            out[r['record_id']] = r
    return list(out.values())


def save(kind, record):
    if kind not in ('image_labels', 'visual_evidence', 'reasoning_reviews', 'adjudications'):
        raise ValueError('Unknown annotation kind')
    r = dict(record)
    if not r.get('record_id') or not r.get('task_id') or not r.get('reviewer'):
        raise ValueError('Missing record_id, task_id or reviewer')
    r['updated_at'] = datetime.now(timezone.utc).isoformat()
    with _STORAGE_LOCK:
        ROOT.mkdir(parents=True, exist_ok=True)
        with _file(kind).open('a', encoding='utf-8') as f:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return r


def delete_visual_evidence(record_id, task, reviewer):
    """Physically remove all historical versions of one evidence record from JSONL.

    Deletes only if the latest record belongs to the current task and reviewer.
    Atomic replace avoids leaving a half-written file on interruption.
    """
    if not record_id or not task or not reviewer:
        raise ValueError('Missing evidence identity')
    with _STORAGE_LOCK:
        path = _file('visual_evidence')
        if not path.exists():
            return False
        latest = next((r for r in records('visual_evidence') if r.get('record_id') == record_id), None)
        if latest is None or latest.get('task_id') != task or latest.get('reviewer') != reviewer:
            return False
        original = path.read_text(encoding='utf-8-sig').splitlines(keepends=True)
        kept = []
        removed = 0
        for line in original:
            if line.strip():
                obj = json.loads(line)
                if obj.get('record_id') == record_id:
                    removed += 1
                    continue
            kept.append(line)
        if not removed:
            return False
        fd, temp_path = tempfile.mkstemp(prefix='.visual_evidence_', suffix='.tmp', dir=str(path.parent))
        try:
            with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
                f.writelines(kept)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        return True


def image_label(task, reviewer):
    return next((r for r in records('image_labels') if r['task_id'] == task and r['reviewer'] == reviewer), None)


def task_manifest(samples, seed=42):
    return [{'task_id': task_id(s['image_id'], seed), 'image_id': s['image_id'],
             'image_path': s.get('image_path', ''), 'stratum': s.get('stratum', '')} for s in samples]


def resolve_image(path):
    raw = str(path or '')
    p = Path(raw)
    if p.is_file():
        return p
    # Windows dataset path mapping: ARCHDIAGRAM_IMAGE_ROOT points to dataset root.
    root = os.getenv('ARCHDIAGRAM_IMAGE_ROOT', '').strip()
    if root:
        normalized = raw.replace('\\', '/')
        parts = normalized.split('/')
        for anchor in ('data', 'images', 'figures'):
            if anchor in parts:
                candidate = Path(root).joinpath(*parts[parts.index(anchor):])
                if candidate.is_file():
                    return candidate
        for depth in (1, 2, 3):
            candidate = Path(root).joinpath(*parts[-depth:])
            if candidate.is_file():
                return candidate
    return None


def _csv(rows, fields):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode('utf-8-sig')


def export_zip():
    schemas = {
        '01_图片级盲标.csv': ('image_labels', ['task_id','reviewer','human_prediction','confidence','has_anomaly','overall_reason','status','updated_at']),
        '02_视觉证据明细.csv': ('visual_evidence', ['task_id','reviewer','evidence_id','category','observation','location','evidence_type','strength','supports','notes','updated_at']),
        '03_Reasoning核查.csv': ('reasoning_reviews', ['task_id','reviewer','baseline','claim_id','model_claim','claim_category','verifiable','supported_by_image','discriminative_value','error_type','notes','updated_at']),
        '04_分歧裁决.csv': ('adjudications', ['task_id','reviewer','final_prediction','decision_notes','updated_at']),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as z:
        for filename, (kind, fields) in schemas.items():
            z.writestr(filename, _csv([r for r in records(kind) if not r.get('deleted')], fields))
    return buffer.getvalue()


def agreement(rows):
    """Cohen kappa for exactly two raters, ignoring Unsure and missing labels."""
    by_task = {}
    for r in rows:
        if r.get('human_prediction') in ('Human', 'AI'):
            by_task.setdefault(r['task_id'], {})[r['reviewer']] = r['human_prediction']
    pairs = [list(x.values()) for x in by_task.values() if len(x) == 2]
    if not pairs:
        return {'paired_n': 0, 'agreement': None, 'kappa': None}
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    a_ai = sum(a == 'AI' for a, _ in pairs) / n
    b_ai = sum(b == 'AI' for _, b in pairs) / n
    pe = a_ai * b_ai + (1-a_ai) * (1-b_ai)
    return {'paired_n': n, 'agreement': po, 'kappa': (po-pe)/(1-pe) if pe < 1 else None}
