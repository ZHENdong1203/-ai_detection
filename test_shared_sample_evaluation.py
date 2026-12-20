import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from detection import sample_manager as sm, paired_evaluation as pe
from detection import experiment as ex

class SharedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.enterContext(patch.object(sm,'SET_DIR',self.root/'sample_sets'))
        self.enterContext(patch.object(ex,'OUT',self.root))
        self.rows=[]
        for i in range(80):
            for j,label in enumerate([0,1,1]):
                p=self.root/f'{i}_{j}.png';p.write_bytes(f'{i}/{j}'.encode())
                self.rows.append(dict(image_id=f'{i}_{j}',label=label,candidate_id=str(i),paper_id=str(i),
                   image_path=str(p),dataset='A',split='dev',generator=f'g{j}',mode=f'm{i%4}'))
    def frozen(self,strategy='paired_balanced_stratified'):
        return sm.freeze(self.rows,strategy)['sample_set_id']
    def test_default_160_both_strategies_deterministic(self):
        for strategy in sm.STRATEGIES[:2]:
            sid=self.frozen(strategy)
            self.assertEqual(sid,sm.freeze(list(reversed(self.rows)),strategy)['sample_set_id'])
            rows=sm.samples_for(sid)
            self.assertEqual(len(rows),160); self.assertEqual(sum(r['label'] for r in rows),80)
            if strategy.startswith('paired'):
                self.assertEqual({r['candidate_id'] for r in rows if r['label']==0},{r['candidate_id'] for r in rows if r['label']==1})
            self.assertEqual(sm.require_frozen(rows)[0],sid)
    def test_strict_shortage_and_subset(self):
        with self.assertRaises(ValueError):sm.freeze(self.rows,'balanced_stratified',81,81)
        rows=sm.samples_for(self.frozen())
        with self.assertRaises(ValueError):sm.require_frozen(rows[:2])
        self.assertRaises(ValueError,sm.require_frozen,[{**rows[0],'label':1-rows[0]['label']},*rows[1:]])
    def test_content_change_and_manifest_tamper(self):
        sid=self.frozen();rows=sm.samples_for(sid)
        Path(rows[0]['image_path']).write_bytes(b'new content')
        with self.assertRaises(ValueError):sm.require_frozen(rows)
        manifest=sm.SET_DIR/(sid+'.json')
        obj=json.loads(manifest.read_text());obj['seed']=100;manifest.write_text(json.dumps(obj))
        with self.assertRaises(ValueError):sm.load(sid)
    def test_pairing_full_denominator_and_hash(self):
        sid=self.frozen();rows=sm.samples_for(sid)
        a=[{**r,'status':'ok','prediction':r['label']} for r in rows]
        b=[{**r,'status':'ok','prediction':r['label']} for r in reversed(rows)]
        a[0]['prediction']=None;a[1]['image_sha256']='different';a.pop(2)
        cfg={k:{'sample_set_id':sid} for k in ('A','B')}
        x=pe.audit({'A':a,'B':b},cfg)
        self.assertEqual(x['target'],160);self.assertEqual(len(x['common']),157)
        self.assertEqual(x['hash_conflicts'],1)
        self.assertAlmostEqual(x['full']['A']['accuracy'],157/160)
        self.assertEqual(x['full']['A']['states']['abstained'],1)
        self.assertEqual(x['full']['A']['states']['missing'],1)
        self.assertEqual(x['full']['B']['coverage'],1)
    def test_legacy_and_mcnemar(self):
        a=[dict(image_id='x',status='ok',label=1,prediction=1)]
        x=pe.audit({'A':a,'B':a})
        self.assertFalse(x['shared']);self.assertEqual(x['common'],['x']);self.assertEqual(x['unverified'],1);self.assertEqual(x['full'],{})
        self.assertAlmostEqual(pe.mcnemar(5,0),.0625);self.assertEqual(pe.mcnemar(0,0),1)
        self.assertEqual(pe.ai_score(dict(ai_score=.7,confidence=.2,prediction=0)),.7)
        self.assertIsNone(pe.ai_score(dict(ai_score=2)))
    def test_baseline_verified_history_reuse_and_legacy_not_reused(self):
        sid=sm.freeze(self.rows,'balanced_stratified',2,2)['sample_set_id']
        rows=sm.samples_for(sid)
        with patch.object(ex,'detect',side_effect=lambda r,*args:{'prediction':r['label'],'confidence':.8}) as detect, patch.object(ex,'model_settings',return_value=('k','url','model')):
            ex.run(rows,'gpt','image_only','first')
            self.assertEqual(detect.call_count,4)
            out,m,_=ex.run(rows,'gpt','image_only','second')
            self.assertEqual(detect.call_count,4);self.assertEqual(m['reused_history'],4)
            self.assertEqual(m['full_sample']['accuracy'],1)
            ex.run(rows,'gpt','image_only','second')
            self.assertEqual(detect.call_count,4)
            ex.run(rows,'gpt','context_aware','context')
            self.assertEqual(detect.call_count,8)
            for folder in ('first','second'):
                path=self.root/'runs'/folder/'predictions.jsonl'
                records=[json.loads(line) for line in path.read_text().splitlines()]
                for r in records:r.pop('image_sha256',None)
                path.write_text(''.join(json.dumps(r)+'\n' for r in records))
            ex.run(rows,'gpt','image_only','legacy_missing_hash')
            self.assertEqual(detect.call_count,12)
    def test_agent_and_parallel_ablation_use_exact_manifest(self):
        from detection import multi_agent_experiment as ma, ablation_parallel as ap
        sid=sm.freeze(self.rows,'paired_balanced_stratified',2,2)['sample_set_id']
        rows=sm.samples_for(sid)
        class FakeDetector:
            model='model'
            def __init__(self,*args,**kwargs):pass
            def predict(self,row,**kwargs):
                return {'prediction':None if row['image_id']==rows[0]['image_id'] else row['label'],
                        'confidence':.8,'ai_score':.6,'agent_trace':{}}
        with patch.object(ma,'OUT',self.root),patch.object(ma,'MultiAgentDetector',FakeDetector):
            result,metrics,folder=ma.run(rows,'gpt','image_only','full','agent_test',pause_on_collapse=False)
            self.assertEqual(len(result),4);self.assertEqual(metrics['full_sample']['accuracy'],.75)
            self.assertEqual(metrics['full_sample']['abstention_rate'],.25)
            events=list(ap.events(rows,'gpt','image_only',['full','no_visual'],'batch',None,workers=2))
            self.assertEqual(sum(e[0]=='done' for e in events),2)
            for name in ('agent_test','batch_full','batch_no_visual'):
                conf=json.loads((self.root/'runs'/name/'config.json').read_text())
                self.assertEqual(conf['sample_set_id'],sid)
                self.assertEqual(conf['image_ids'],sorted(r['image_id'] for r in rows))
            with self.assertRaises(ValueError):ma.run(rows[:2],'gpt','image_only','full','bad')
    def test_conclusion_tradeoff(self):
        a=dict(human=79,ai=79,accuracy=.52,macro_f1=.49,recall_ai=.29,human_fpr=.25)
        b=dict(human=79,ai=79,accuracy=.5,macro_f1=.35,recall_ai=.02,human_fpr=.02)
        self.assertIn('权衡',pe.conclusion(a,b,21,18,True))
        self.assertIn('描述性',pe.conclusion(a,b,21,18,False))

if __name__=='__main__':unittest.main()
