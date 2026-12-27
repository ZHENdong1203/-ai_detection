"""Regression tests for annotation dashboard; no APIs or experiment inputs."""
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from detection import annotation_workflow as aw
from detection.annotation_agreement_report import build_report, manifest_ids
from detection.annotation_agreement_ui import _export, _heatmap


def label(task, reviewer, value, anomaly='yes', confidence=4, **kw):
    return {'task_id': task, 'reviewer': reviewer, 'human_prediction': value,
            'has_anomaly': anomaly, 'confidence': confidence, 'status': 'completed', **kw}


def ev(task, reviewer, cat, kind='anomaly', **kw):
    return {'task_id': task, 'reviewer': reviewer, 'category': cat,
            'evidence_type': kind, **kw}


class AgreementReportTests(unittest.TestCase):
    def setUp(self):
        self.labels = [label('t1','A01','AI'), label('t1','A02','AI'),
                       label('t2','A01','Human','no'), label('t2','A02','AI','uncertain'),
                       label('t3','A01','Unsure','uncertain'), label('t3','A02','Unsure','no'),
                       label('t4','A01','Human'), label('t5','A02','Human')]
        self.evidence = [ev('t1','A01','V1'), ev('t1','A01','V1'), ev('t1','A02','V1'),
                         ev('t2','A01','V1'), ev('t2','A02','V2','regularity'),
                         ev('t3','A01','V1'), ev('t3','A02','V1',deleted=True),
                         ev('t4','A01','V1')]

    def test_pairing_and_denominators(self):
        r = build_report(self.labels, self.evidence)
        self.assertEqual(r['audit']['paired'],3)
        self.assertEqual(r['audit']['only_A01'],1)
        self.assertEqual(r['audit']['only_A02'],1)
        self.assertEqual(r['source']['n'],3)
        self.assertAlmostEqual(r['source']['agreement'],2/3)
        self.assertAlmostEqual(r['source']['kappa'],.5)
        self.assertEqual(r['binary_source']['n'],2)
        self.assertEqual(r['binary_source']['agreement'],.5)
        self.assertEqual(r['anomaly']['n'],1)
        self.assertIsNone(r['anomaly']['kappa'])
        self.assertEqual(r['anomaly_all']['n'],3)
        self.assertEqual(r['source']['matrix'],[[0,1,0],[0,1,0],[0,0,1]])

    def test_evidence_overlap_and_missing(self):
        r = build_report(self.labels, self.evidence)
        self.assertEqual(r['audit']['evidence_paired'],2)
        v1, v2 = r['dimensions'][:2]
        self.assertEqual(v1['双方均记录'],1)
        self.assertEqual(v1['仅A01记录'],1)
        self.assertEqual(v1['Jaccard'],.5)
        self.assertIsNone(v2['Jaccard'])

    def test_scope_and_duplicates(self):
        r = build_report(self.labels + [label('t1','A02','Human',updated_at='2026-12-27')], self.evidence, {'t1','missing'})
        self.assertEqual(r['audit']['scope_size'],2)
        self.assertEqual(r['audit']['paired'],1)
        self.assertEqual(r['audit']['duplicate_task_reviewer'],1)
        self.assertEqual(r['source']['agreement'],0)
        self.assertEqual(manifest_ids(b'image_id\nx\nx\ny\n'), {aw.task_id('x'),aw.task_id('y')})
        self.assertEqual(manifest_ids(b'task_id\nt1\n'),{'t1'})
        with self.assertRaises(ValueError):
            manifest_ids(b'other\nx\n')

    def test_empty_source_and_export(self):
        self.assertIsNone(build_report([],[])['source']['agreement'])
        r = build_report(self.labels+[label('t6','A01','bad'),label('t6','A02','AI')],self.evidence)
        self.assertEqual(r['audit']['excluded_invalid_source'],1)
        with zipfile.ZipFile(io.BytesIO(_export(r))) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(json.loads(z.read('agreement_report.json'))['audit'], r['audit'])
            self.assertIn('agreement_summary.csv',z.namelist())
        self.assertEqual(list(_heatmap(r['source'],'test').data[0].z),r['source']['matrix'])

    def test_deleted_latest_label_excluded(self):
        r = build_report(self.labels+[label('t1','A02','AI',deleted=True,updated_at='2026-12-27')],self.evidence)
        self.assertEqual(r['audit']['paired'],2)


    def test_actual_streamlit_page_and_filter(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'annotation_v2'
            root.mkdir()
            for filename, rows in [('image_labels', self.labels), ('visual_evidence', self.evidence)]:
                (root/(filename+'.jsonl')).write_text(
                    '\n'.join(json.dumps(dict(r, record_id=str(i))) for i, r in enumerate(rows)),
                    encoding='utf-8')
            script = f"""
from pathlib import Path
import streamlit as st
from detection import annotation_workflow as aw, annotation_agreement_ui as page, ui
aw.ROOT = Path({str(root)!r})
page.OUT = Path({str(Path(tmp))!r})
st.session_state['simple_detection_page'] = '人工标注一致性'
ui.render()
"""
            # Restore module paths after the AppTest script exits.
            from detection import annotation_agreement_ui as page
            original_root, original_out = aw.ROOT, page.OUT
            try:
                app = AppTest.from_string(script).run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get('plotly_chart')), 6)
                app.radio(key='agreement_detail_filter').set_value('来源分歧').run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.dataframe[1].value), 1)
                (root/'image_labels.jsonl').unlink()
                app.run()
                self.assertFalse(app.exception)
                self.assertTrue(app.warning)
            finally:
                aw.ROOT, page.OUT = original_root, original_out


if __name__ == '__main__':
    unittest.main()
