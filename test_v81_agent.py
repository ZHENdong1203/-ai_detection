"""V8.1 offline tests with real frozen manifests and actual grouped fitting."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
from detection import v7, v8_agent as old_ctrl, v8_agent_experiment as old, v81_agent as ctrl, v81_fusion as fusion, v81_agent_experiment as runner, sample_manager as sm
from test_v7 import raw

class V81Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.enterContext(patch.object(sm,'SET_DIR',self.root/'sets'))
        self.enterContext(patch.object(runner,'OUT',self.root/'out'))
        self.enterContext(patch.object(old,'model_settings',return_value=('k','url','mock-model')))
        self.detect=self.enterContext(patch.object(old,'detect',side_effect=self.fake_detect))
        self.enterContext(patch('detection.v7_tools.extract',side_effect=lambda path,schema:raw(int(Path(path).stem[-1]))))
        self.plan=self.enterContext(patch.object(old_ctrl,'call_model',side_effect=self.plan_call))
        self.review=self.enterContext(patch.object(ctrl,'call_blind',side_effect=self.review_call))
    def fake_detect(self,sample,provider,mode):
        self.assertIn(set(sample),({'image_path'},{'image_path','caption','context'}))
        return {'prediction':0,'confidence':.85,'provider':provider,'model':'mock-model','input_mode':mode,
                'prompt_version':old.BASE_VERSION,'prompt_hash':old.BASE_HASH,'api_calls':1,'prompt_tokens':10,'completion_tokens':5,'reasoning':'initial'}
    def output(self,d,provider):
        return {'decision':d,'provider':provider,'model':'mock-model','raw_response':json.dumps(d),'api_calls':1,'prompt_tokens':8,'completion_tokens':4,'latency_s':.01}
    def plan_call(self,kind,obs,sample,provider):
        self.assertEqual(kind,'plan')
        return self.output({'tools':['color' if obs['core_visual_features']['flat_fill_residual_mean']<.5 else 'texture'],'need_review':False,'reason':'observed gap'},provider)
    def review_call(self,obs,sample,provider):
        self.assertEqual(set(obs),set(ctrl.PROTOCOL['blind_fields']))
        self.assertFalse({'initial_ai_score','initial_prediction','initial_reasoning','gate_reasons','label','anchor_score'}&set(obs))
        self.assertIn(set(sample),({'image_path'},{'image_path','caption','context'}))
        d={'action':'inspect' if obs['available_tools'] else 'finish','tool':obs['available_tools'][0] if obs['available_tools'] else None,
           'ai_score':.7,'uncertainty':.2,'human_evidence':['straight lines'],'ai_evidence':['local texture'],'reason':'independent'}
        return self.output(d,provider)
    def samples(self,dataset='A',offset=0):
        rows=[]
        for i in range(15):
            for y in (0,1):
                p=self.root/f'{dataset}_{offset+i}_{y}.png';Image.new('RGB',(40,32),((offset+i)%255,y*120,50 if dataset=='B' else 0)).save(p)
                rows.append({'image_id':f'{dataset}_{offset+i}_{y}','dataset':dataset,'label':y,'paper_id':f'paper_{offset+i}',
                    'candidate_id':f'cand_{offset+i}','image_path':str(p),'generator':'gpt' if y else None,'mode':'text' if y else None,
                    'label_basis':'synthetic_test','caption':'Figure','context':'Method'})
        return sm.samples_for(sm.freeze(rows,'full',source=dataset)['sample_set_id'])
    def test_gate(self):
        self.assertEqual(ctrl.gate(.15,.77,False,'no_conflict_gate'),[])
        self.assertIn('decision_conflict',ctrl.gate(.15,.77,False,'full'))
        self.assertIn('decision_conflict',ctrl.gate(.15,.77,False,'no_planning'))
        self.assertEqual(ctrl.gate(.15,.77,True,'no_reflection'),[])
        self.assertEqual(ctrl.gate(.15,.1,False,'full'),[])
    def test_inner_anchor_holdout_isolation(self):
        # Changing any outer-held-out label must not affect inner scores for outer training rows.
        rng=np.random.default_rng(42);group=np.repeat(np.arange(15),2);y=np.tile([0,1],15);x=rng.normal(size=(30,6));tr=np.arange(24)
        a=fusion.inner_anchor(x,y,group,tr);alt=y.copy();alt[24:]=1-alt[24:]
        b=fusion.inner_anchor(x,alt,group,tr)
        np.testing.assert_array_equal(a,b)
    def test_batch_and_offline(self):
        samples=self.samples()
        out=runner.run_many(samples,'gpt',runner.ABLATIONS,'batch')
        self.assertEqual(set(out),set(runner.ABLATIONS));self.assertEqual(len(out['full'][0]),30)
        self.assertEqual(self.detect.call_count,30);self.assertEqual(self.plan.call_count,30)
        self.assertGreater(self.review.call_count,0)
        for a,b,c in zip(out['full'][0],out['no_reflection'][0],out['no_conflict_gate'][0]):
            self.assertEqual(a['image_id'],b['image_id']);self.assertEqual(a['fold'],b['fold'])
            self.assertEqual(b['review_calls'],0);self.assertIsNone(b['agent_trace']['fusion_features']['review.ai_score'])
            self.assertEqual(c['review_calls'],0)
            self.assertLessEqual(a['optional_tool_calls'],2)
        self.assertTrue(all(r['v7_anchor_score']==s['ai_score'] for r,s in zip(out['full'][0],out['v7'][0])))
        stage=runner.OUT/runner.STAGE_DIR/'batch'
        self.assertTrue((stage/'frozen_model.json').is_file())
        saved=out['full'][0]
        before=(self.detect.call_count,self.plan.call_count,self.review.call_count)
        # Delete result publication, not evidence. Offline restore must not call any provider.
        import shutil
        shutil.rmtree(runner.OUT/'runs'/'batch')
        restored=runner.publish_saved_run('batch')
        self.assertEqual(saved,restored['full'][0]);self.assertEqual(before,(self.detect.call_count,self.plan.call_count,self.review.call_count))
        # Frozen independent B must use exactly the stored A model, with no source overlap.
        b=runner.run_many(self.samples('B',100),'gpt',('full',),'heldout',frozen_model_path=stage/'frozen_model.json')
        self.assertEqual(len(b['full'][0]),30)
        self.assertTrue(all(r['fold'] is None for r in b['full'][0]))
    def test_parse_blind_rejects_invalid(self):
        with self.assertRaises(ValueError):ctrl.parse_blind('{"action":"finish","tool":null,"ai_score":0.5,"reason":"x"}',[])

if __name__=='__main__':unittest.main()
