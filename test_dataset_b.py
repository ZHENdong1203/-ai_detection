"""Dataset B integration tests. No real model calls."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from detection import dataset_b as b, sample_manager as sm
from detection import dataset_b_test as t

class DatasetBTests(unittest.TestCase):
    def test_shipped_metadata_matches_300(self):
        rows=b.load_manifest()
        self.assertEqual(len(rows),300)
        self.assertEqual(sum(r['label'] for r in rows),141)
        self.assertEqual(len({r['paper_id'] for r in rows}),257)
        self.assertTrue(all(r['caption'] and r['context'] for r in rows))
        self.assertTrue(all('expert_id' not in r and 'confidence' not in r for r in rows))
        source=json.loads((b.B_DIR/'source_audit.json').read_text())
        self.assertEqual(source['review_status'],{'待补充':1,'完整':299})

    def test_join_and_freeze_exact_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);images=d/'images';images.mkdir()
            ps=[];cs=[];rs=[];reviews=[]
            for i,answer in enumerate(('否','是')):
                cid=f'c{i}';pid=f'p{i}';file=f'{cid}.png'
                ps.append({'paper_id':pid,'year':2024,'venue':'ICLR','title':pid,'paper_url':'https://example.com'})
                cs.append({'candidate_id':cid,'paper_id':pid,'year':2024,'venue':'ICLR','image_path':'data\\candidates\\'+file,'caption':'caption','method_context':'method\u2028context'})
                rs.extend([{'candidate_id':cid,'status':'需重新裁剪'},{'candidate_id':cid,'status':'通过'}])
                reviews.append({'复审编号':b.review_id(cid),'是否疑似AI生成或编辑':answer,'标注状态':'完整'})
                Image.new('RGB',(4,4),(i*200,0,0)).save(images/file)
            for name,rows in [('papers',ps+[ps[0]]),('candidates',cs),('original_figure_reviews',rs)]:
                (d/(name+'.jsonl')).write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows),encoding='utf-8')
            with (d/'expert_reviews_v5.csv').open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=reviews[0].keys());w.writeheader();w.writerows(reviews)
            audit=b.write_manifest(d,d,expected=2)
            self.assertEqual(audit['duplicate_paper_records'],1)
            self.assertEqual(audit['matched'],2)
            self.assertEqual(b.write_manifest(d,d,expected=2),audit)
            rows=b.load_manifest(d/'labels.jsonl',expected=2)
            self.assertEqual(rows[0]['context'],'method\ncontext')
            with patch.object(sm,'SET_DIR',d/'sets'):
                samples=b.freeze_all(rows,images)
                self.assertEqual(len(samples),2)
                self.assertEqual({r['dataset'] for r in samples},{'B'})
                self.assertEqual(len({r['image_sha256'] for r in samples}),2)
                (images/'c0.png').unlink()
                with self.assertRaises(FileNotFoundError):b.freeze_all(rows,images)

    def test_frozen_runner_and_result_catalog(self):
        from test_v82_agent import V82Tests
        from detection import v82_agent_experiment as runner, baseline, v7, v82_fusion
        fixture=V82Tests('test_gate')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        with patch.object(t,'OUT',runner.OUT),patch.object(baseline,'model_settings',return_value=('k','url','mock-model')):
            samples_a=fixture.samples()
            runner.run_many(samples_a,'gpt',('full',),'a_training')
            model=next(iter(t.model_options().values()))
            samples_b=fixture.samples('B',100)
            with patch.object(v7,'fit_params',side_effect=AssertionError('B must not train')),patch.object(v82_fusion,'fit',side_effect=AssertionError('B must not train')):
                name,result=t.run_test(samples_b,model,'full')
                self.assertEqual(len(result['full'][0]),30)
                self.assertTrue(all(r['fold'] is None for r in result['full'][0]))
                called=fixture.detect.call_count
                t.run_test(samples_b,model,'full')
                self.assertEqual(fixture.detect.call_count,called)
            groups=t.result_groups()
            self.assertEqual(set(groups),{('V8.2',name)})
            summary,details,comparisons=t.summarize(groups[('V8.2',name)])
            self.assertEqual(set(details),{'baseline','v7','full'})
            self.assertTrue(all(r['N']==30 for r in summary))
            self.assertEqual(len(comparisons),2)

    def test_missing_image_ui(self):
        from streamlit.testing.v1 import AppTest
        from detection import dataset_b_ui
        with tempfile.TemporaryDirectory() as tmp:
            script=f"""
from pathlib import Path
import streamlit as st
from detection import ui, dataset_b as b
st.session_state['simple_detection_page']='Dataset B 独立测试'
st.session_state['dataset_b_image_dir']={tmp!r}
ui.render()
"""
            app=AppTest.from_string(script).run(timeout=30)
            self.assertFalse(app.exception)
            self.assertIn('Dataset B 独立测试',app.radio(key='simple_detection_page').options)
            self.assertTrue(any(x.value=='0/300' for x in app.metric))

if __name__=='__main__':unittest.main()
