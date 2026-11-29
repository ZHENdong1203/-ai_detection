"""Offline diagnostic analysis of existing Benchmark runs; no API calls."""
import csv
import io
import json
from collections import Counter
from pathlib import Path
from .benchmark import OUT, read_jsonl

LABELS = {0: 'Human', 1: 'AI'}
TYPES = ('TP', 'TN', 'FP', 'FN', 'execution_error', 'unknown')


def classify(row):
    if row.get('status') != 'ok':
        return 'execution_error'
    true, pred = row.get('label'), row.get('prediction')
    if true not in (0, 1) or pred not in (0, 1):
        return 'unknown'
    return {(1, 1): 'TP', (0, 0): 'TN', (0, 1): 'FP', (1, 0): 'FN'}[(true, pred)]


def list_runs():
    base = OUT / 'runs'
    return sorted((p.name for p in base.iterdir() if p.is_dir() and not p.is_symlink()), reverse=True) if base.exists() else []


def load_run(name):
    base = (OUT / 'runs').resolve()
    folder = (base / name).resolve()
    if folder.parent != base or not folder.is_dir() or (base / name).is_symlink():
        raise ValueError('Invalid experiment directory')
    config_path = folder / 'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    latest = {}
    for row in read_jsonl(folder / 'predictions.jsonl'):
        if row.get('image_id'):
            # Keep last successful record, otherwise latest error for that image.
            key = row['image_id']
            if row.get('status') == 'ok' or key not in latest or latest[key].get('status') != 'ok':
                latest[key] = row
    return config, [{**r, 'error_type': classify(r)} for r in latest.values()]


def summarize(rows):
    counts = Counter(r['error_type'] for r in rows)
    return {key: counts.get(key, 0) for key in TYPES}


def compare_runs(first, second):
    """Join on image_id; do not silently compare mismatched labels or image files."""
    a = {r['image_id']: r for r in first if r.get('image_id') and r.get('status') == 'ok'}
    b = {r['image_id']: r for r in second if r.get('image_id') and r.get('status') == 'ok'}
    compared = []
    for key in sorted(a.keys() & b.keys()):
        left, right = a[key], b[key]
        if left.get('label') != right.get('label') or left.get('image_path') != right.get('image_path'):
            continue
        was_correct = left.get('prediction') == left.get('label')
        now_correct = right.get('prediction') == right.get('label')
        change = ('corrected' if not was_correct and now_correct else
                  'regressed' if was_correct and not now_correct else
                  'unchanged_correct' if was_correct else 'unchanged_wrong')
        compared.append({'image_id': key, 'label': left.get('label'),
                         'generator': left.get('generator'), 'mode': left.get('mode'),
                         'before_prediction': left.get('prediction'), 'after_prediction': right.get('prediction'),
                         'before_reasoning': left.get('reasoning', ''), 'after_reasoning': right.get('reasoning', ''),
                         'change': change, 'image_path': left.get('image_path')})
    return compared


def csv_bytes(rows):
    if not rows:
        return b''
    columns = list(dict.fromkeys(k for row in rows for k in row))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction='ignore')
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value for key, value in row.items()})
    return output.getvalue().encode('utf-8-sig')
