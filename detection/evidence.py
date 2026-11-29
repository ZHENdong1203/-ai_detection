"""Human-reviewed evidence records, separate from model predictions.

An observation being present does NOT imply it distinguishes Human from AI.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from .benchmark import OUT

EVIDENCE_TYPES = ('visual', 'structural', 'semantic', 'other')
SUPPORTS = ('AI', 'Human', 'neither', 'uncertain')
RELIABILITY = ('unassessed', 'weak', 'moderate', 'strong')


def _path():
    return OUT / 'evidence' / 'annotations.jsonl'


def read_annotations():
    latest = {}
    path = _path()
    if not path.exists():
        return latest
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid evidence JSON at line {number}: {exc}') from exc
        if record.get('annotation_id'):
            latest[record['annotation_id']] = record
    return latest


def save_annotation(record):
    required = ('annotation_id', 'image_id', 'evidence_type', 'observation', 'supports', 'reviewer')
    if any(not str(record.get(field, '')).strip() for field in required):
        raise ValueError('Missing annotation fields')
    if record['evidence_type'] not in EVIDENCE_TYPES or record['supports'] not in SUPPORTS:
        raise ValueError('Invalid evidence category or support label')
    if record.get('reliability', 'unassessed') not in RELIABILITY:
        raise ValueError('Invalid reliability')
    record = dict(record)
    record['updated_at'] = datetime.now(timezone.utc).isoformat()
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
    return record
