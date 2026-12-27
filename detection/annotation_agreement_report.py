"""Read-only paired annotation audit for the A01/A02 dashboard."""
import csv
import io
from collections import Counter, defaultdict
from . import annotation_workflow as aw
from .agreement import REVIEWERS, agreement

SOURCE = ('Human', 'AI', 'Unsure')
ANOMALY = ('no', 'yes', 'uncertain')
CONFIDENCE = (1, 2, 3, 4, 5)


def manifest_ids(content):
    """Accept the exported original sample manifest, deduplicate task IDs."""
    reader = csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
    if not reader.fieldnames or not {'task_id', 'image_id'}.intersection(reader.fieldnames):
        raise ValueError('清单必须包含 task_id 或 image_id 列。')
    ids = set()
    for row in reader:
        task = (row.get('task_id') or '').strip()
        image = (row.get('image_id') or '').strip()
        if not task and image:
            task = aw.task_id(image)
        if not task:
            raise ValueError('清单中存在没有 task_id/image_id 的行。')
        ids.add(task)
    if not ids:
        raise ValueError('标注清单为空。')
    return ids


def _confidence(value):
    try:
        if isinstance(value, bool):
            return None
        n = float(value)
        return int(n) if n in CONFIDENCE else None
    except (TypeError, ValueError, OverflowError):
        return None


def _paired_summary(detail, left, right, categories):
    pairs = [(row[left], row[right]) for row in detail
             if row[left] in categories and row[right] in categories]
    counts = Counter(pairs)
    return {**agreement(pairs), 'same': sum(a == b for a, b in pairs),
            'different': sum(a != b for a, b in pairs),
            'categories': list(categories),
            'matrix': [[counts[a, b] for b in categories] for a in categories]}


def build_report(labels, evidence, scope=None):
    """One paired image/task is one unit; no labels from experiments are used."""
    allowed = set(scope) if scope is not None else None
    pairs = defaultdict(dict)
    duplicates = 0
    for r in labels:
        reviewer = r.get('reviewer')
        task = str(r.get('task_id') or '').strip()
        if not task or reviewer not in REVIEWERS or (allowed is not None and task not in allowed):
            continue
        old = pairs[task].get(reviewer)
        if old is not None:
            duplicates += 1
            if str(r.get('updated_at') or '') < str(old.get('updated_at') or ''):
                continue
        pairs[task][reviewer] = r
    completed = {t: {k: r for k, r in members.items()
                     if r.get('status') == 'completed' and not r.get('deleted')}
                 for t, members in pairs.items()}
    completed = {t: members for t, members in completed.items() if members}
    common = sorted(t for t in completed if all(k in completed[t] for k in REVIEWERS))
    common_set = set(common)
    positive = defaultdict(set)
    coverage = set()
    for r in evidence:
        task = str(r.get('task_id') or '').strip()
        reviewer = r.get('reviewer')
        cat = r.get('category')
        kind = r.get('evidence_type')
        if task not in common_set or reviewer not in REVIEWERS or cat not in aw.CATEGORIES \
                or kind not in ('anomaly', 'regularity', 'uncertain') or r.get('deleted'):
            continue
        key = (task, reviewer)
        coverage.add(key)
        if kind == 'anomaly':
            positive[key].add(cat)
    detail = []
    for task in common:
        a, b = (completed[task][k] for k in REVIEWERS)
        values = {k: r.get('human_prediction') if r.get('human_prediction') in SOURCE else None
                  for k, r in zip(REVIEWERS, (a, b))}
        anomalies = {k: r.get('has_anomaly') if r.get('has_anomaly') in ANOMALY else None
                     for k, r in zip(REVIEWERS, (a, b))}
        valid = all(values[k] is not None for k in REVIEWERS)
        detail.append({'task_id': task, 'A01': values['A01'], 'A02': values['A02'],
                       '来源一致': values['A01'] == values['A02'] if valid else None,
                       'A01异常': anomalies['A01'], 'A02异常': anomalies['A02'],
                       'A01置信度': _confidence(a.get('confidence')),
                       'A02置信度': _confidence(b.get('confidence')),
                       'A01证据覆盖': (task, 'A01') in coverage,
                       'A02证据覆盖': (task, 'A02') in coverage,
                       'A01异常维度': ', '.join(sorted(positive[task, 'A01'])),
                       'A02异常维度': ', '.join(sorted(positive[task, 'A02']))})
    source = _paired_summary(detail, 'A01', 'A02', SOURCE)
    binary_source = _paired_summary(detail, 'A01', 'A02', SOURCE[:2])
    anomaly = _paired_summary(detail, 'A01异常', 'A02异常', ANOMALY[:2])
    anomaly_all = _paired_summary(detail, 'A01异常', 'A02异常', ANOMALY)
    confidence = _paired_summary(detail, 'A01置信度', 'A02置信度', CONFIDENCE)
    confidence['mean'] = {k: sum(v)/len(v) if v else None for k in REVIEWERS
                          for v in [[r[k+'置信度'] for r in detail if r[k+'置信度'] is not None]]}
    # Compare positive anomaly recordings, deduping repeated findings of one category.
    # Missing evidence is not negative; the primary Jaccard uses only pairs where
    # both annotators recorded >=1 valid evidence of any category.
    comparable = [t for t in common if all((t, k) in coverage for k in REVIEWERS)]
    dims = []
    for cat, name in aw.CATEGORIES.items():
        flags = [(cat in positive[t, 'A01'], cat in positive[t, 'A02']) for t in comparable]
        both = sum(a and b for a, b in flags)
        left = sum(a and not b for a, b in flags)
        right = sum(b and not a for a, b in flags)
        union = both + left + right
        dims.append({'维度': cat, '名称': name, '共同证据任务数': len(comparable),
                     'A01记录异常': both + left, 'A02记录异常': both + right,
                     '双方均记录': both, '仅A01记录': left, '仅A02记录': right,
                     '至少一方记录': union, 'Jaccard': both / union if union else None,
                     '记录状态一致率': agreement(flags)['agreement'],
                     '记录状态Kappa': agreement(flags)['kappa']})
    counts = {k: sum(k in members for members in completed.values()) for k in REVIEWERS}
    audit = {'scope_size': len(allowed) if allowed is not None else None,
             'unique_completed_tasks': len(completed), 'A01': counts['A01'], 'A02': counts['A02'],
             'paired': len(common), 'only_A01': counts['A01'] - len(common),
             'only_A02': counts['A02'] - len(common), 'duplicate_task_reviewer': duplicates,
             'excluded_invalid_source': len(common) - source['n'],
             'evidence_paired': len(comparable)}
    return {'audit': audit, 'source': source, 'binary_source': binary_source,
            'anomaly': anomaly, 'anomaly_all': anomaly_all, 'confidence': confidence,
            'dimensions': dims, 'detail': detail}
