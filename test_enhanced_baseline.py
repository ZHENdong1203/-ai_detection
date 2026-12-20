"""Tests for partner algorithms, shared immutable cohort, checkpoint/resume and API input.
Tests use synthetic images and mocked providers; no real model requests.
"""
import json, tempfile, unittest, sys
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace, ModuleType
from PIL import Image
from detection import enhanced_baseline as eb, sample_manager as sm, v7
from detection.portable_paths import short_run_id,flat_checkpoint,path_preflight
class EnhancedTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.enterContext(patch.object(sm,'SET_DIR',self.root/'sets'))
        self.enterContext(patch.object(eb,'OUT',self.root/'out'))
        self.enterContext(patch.object(eb.base,'model_settings',side_effect=lambda p:('key','url','mock-'+p)))
        self.direct=self.enterContext(patch.object(eb.base,'detect',side_effect=self.fake_direct))
        self.stage=self.enterContext(patch.object(eb,'call_stage',side_effect=self.fake_stage))
        rows=[]
        for i in range(4):
            p=self.root/f'{i}.png';Image.new('RGB',(16,16),(i*40,20,100)).save(p)
            rows.append({'image_id':f'i{i}','dataset':'A','label':i%2,'label_basis':'mock','paper_id':f'p{i}',
                         'candidate_id':f'c{i}','generator':'gpt' if i%2 else None,'mode':'text' if i%2 else None,
                         'image_path':str(p),'caption':'caption '+str(i),'context':'context '+str(i)})
        self.samples=sm.samples_for(sm.freeze(rows,'full',source='A')['sample_set_id'])
    def fake_direct(self,sample,provider,mode,max_retries=0):
        self.assertEqual(set(sample),{'image_path'} if mode=='image_only' else {'image_path','caption','context'})
        self.assertEqual(max_retries,0)
        return {'prediction':int(provider=='gpt'),'confidence':.8 if provider=='gpt' else .9,
                'provider':provider,'model':'mock-'+provider,'input_mode':mode,'prompt_version':eb.base.PROMPT_VERSION,
                'prompt_hash':eb.base.PROMPT_HASH,'api_calls':1,'prompt_tokens':10,'completion_tokens':4}
    def fake_stage(self,sample,provider,kind,prior=None):
        self.assertIn(set(sample),({'image_path'},{'image_path','caption','context'}))
        meta={'provider':provider,'model':'mock-'+provider,'returned_model':'mock-'+provider,'api_calls':1,
              'prompt_tokens':11,'completion_tokens':6,'latency_s':.01}
        if kind=='evidence':
            self.assertIsNone(prior);return {**meta,'evidence':{'ai_evidence':'text','human_evidence':'lines','uncertainty':'high'}}
        if kind=='verify':
            self.assertEqual(set(prior),{'evidence'});return {**meta,'evidence':{'verified_evidence':'lines','rejected_evidence':'text','uncertainty':'medium'}}
        if kind=='final':self.assertEqual(set(prior),{'evidence','verify'})
        if kind=='structured':self.assertIsNone(prior)
        pred=int(kind in ('repeat_2','repeat_3','repeat_5','final'))
        return {**meta,'prediction':pred,'confidence':.8,'reasoning':kind}
    def test_all_nine_shared_calls_and_exact_rules(self):
        out,rep=eb.run_many(self.samples,'gpt','image_only',eb.METHODS,'all')
        self.assertEqual(len(out),11)
        self.assertEqual(self.direct.call_count,8);self.assertEqual(self.stage.call_count,36)
        self.assertEqual(rep['new_model_steps_this_invocation'],44)
        self.assertEqual(rep['cumulative_unique_cost']['successful_model_steps'],44)
        expected={'ensemble_or':1,'ensemble_and':0,'ensemble_equal':0,'ensemble_weighted':1,'sc1':0,'sc3':1,'sc5':1,'multi_step':1,'structured':0}
        for k,p in expected.items():
            self.assertEqual([r['prediction'] for r in out[k][0]],[p]*4)
            self.assertEqual(out[k][1]['full_sample']['valid'],4)
        self.assertEqual(out['sc1'][0][0]['baseline_trace']['repeats'],out['sc5'][0][0]['baseline_trace']['repeats'][:1])
        self.assertEqual(out['sc3'][0][0]['baseline_trace']['repeats'],out['sc5'][0][0]['baseline_trace']['repeats'][:3])
        eb.run_many(self.samples,'gpt','image_only',eb.METHODS,'all')
        self.assertEqual(self.stage.call_count,36);self.assertEqual(self.direct.call_count,8)
        table,a,_=eb.compare_frozen(self.samples,{k:out[k][2] for k in out},'image_only')
        self.assertEqual(len(a['common']),4);self.assertTrue(all(r['n']==4 for r in table))
    def test_context_and_history(self):
        out,_=eb.run_many(self.samples,'qwen','context_aware',['sc1','ensemble_equal'],'ctx')
        self.assertTrue(all('caption' in c.args[0] and 'context' in c.args[0] for c in self.stage.call_args_list))
        history={p:out['direct_'+p][2] for p in ('gpt','qwen')}
        self.direct.reset_mock(); self.stage.reset_mock()
        new,rep=eb.run_many(self.samples,'qwen','context_aware',list(eb.ENSEMBLE),'reused',history)
        self.assertEqual(self.direct.call_count,0);self.assertEqual(self.stage.call_count,0)
        self.assertEqual(rep['cumulative_unique_cost']['successful_model_steps'],0)
        self.assertEqual(rep['methods']['ensemble_or']['full_sample']['valid'],4)
        with self.assertRaises(ValueError):eb.run_many(self.samples,'gpt','image_only',['ensemble_or'],'wrongmode',history)
        with self.assertRaises(ValueError):eb.compare_frozen(self.samples,{'context':new['ensemble_or'][2]},'image_only')
        with self.assertRaises(ValueError):eb.run_many(self.samples[:-1],'gpt','image_only',['sc1'],'subset')
    def test_budget_checkpoint_and_partial_denominator(self):
        _,report=eb.run_many(self.samples,'gpt','image_only',['sc5'],'budget',max_new_steps=2)
        self.assertIsNotNone(report['stopped_reason']);self.assertEqual(report['methods']['sc5']['full_sample']['n'],4)
        self.assertEqual(report['methods']['sc5']['full_sample']['valid'],0)
        self.assertEqual(self.direct.call_count,1);self.assertEqual(self.stage.call_count,1)
        out,report=eb.run_many(self.samples,'gpt','image_only',['sc5'],'budget')
        self.assertEqual(self.direct.call_count,4);self.assertEqual(self.stage.call_count,20)
        self.assertEqual(report['methods']['sc5']['full_sample']['valid'],4)
        with self.assertRaises(ValueError):eb.run_many(self.samples,'gpt','image_only',['sc3'],'budget')
    def test_unknown_usage_pause_and_explicit_ack(self):
        self.stage.side_effect=eb.UnknownUsage('mock timeout')
        _,report=eb.run_many(self.samples,'gpt','image_only',['sc1'],'unknown')
        self.assertIn('mock timeout',report['stopped_reason'])
        self.assertEqual(report['cumulative_unique_cost']['unknown_usage_requests'],1)
        with self.assertRaises(ValueError):eb.run_many(self.samples,'gpt','image_only',['sc1'],'unknown')
        self.stage.side_effect=self.fake_stage
        _,report=eb.run_many(self.samples,'gpt','image_only',['sc1'],'unknown',ack_unknown=True)
        self.assertEqual(report['methods']['sc1']['full_sample']['valid'],4)
    def test_bad_checkpoint_and_hash(self):
        eb.run_many(self.samples,'gpt','image_only',['sc1'],'tamper')
        path=flat_checkpoint(eb.OUT/'enhanced_baseline_runs'/'tamper','i0','repeat_1')
        rec=v7.load_json(path);rec['payload']['prediction']=1;v7.write_json(path,rec)
        count=self.stage.call_count
        out,report=eb.run_many(self.samples,'gpt','image_only',['sc1'],'tamper')
        self.assertEqual(self.stage.call_count,count)
        self.assertEqual(report['methods']['sc1']['full_sample']['valid'],3)
        self.assertEqual(report['cumulative_unique_cost']['invalid_checkpoint_records'],1)
        Image.new('RGB',(16,16),'red').save(self.samples[0]['image_path'])
        with self.assertRaises(ValueError):eb.run_many(self.samples,'gpt','image_only',['sc1'],'changed')
    def test_path_budget(self):
        rid=short_run_id('v8_gpt_i',{'sid':'set_'+'a'*64});self.assertLess(len(rid),30)
        path=flat_checkpoint(self.root/rid,'i'*64,'review_'+'a'*64)
        self.assertEqual(len(path.name),69);self.assertEqual(path.parent.name,'checkpoints')
        with self.assertRaises(ValueError):path_preflight([self.root/('x'*250)],windows=True)
        path_preflight([path],windows=True)
    def test_mock_api_wrapper(self):
        # Verify the actual request JSON and parser, without a live endpoint.
        captured=[]
        def create(**kwargs):
            captured.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"prediction":"Human","confidence":0.8,"reasoning":"visible lines"}'),finish_reason='stop')],model='mock-gpt-snapshot',usage=SimpleNamespace(prompt_tokens=25,completion_tokens=6))
        mod=ModuleType('openai')
        mod.OpenAI=lambda **kwargs:SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch.dict(sys.modules,{'openai':mod}):
            for kind in ('repeat_1','structured'):
                result=ORIGINAL_STAGE(v7.vlm_input(self.samples[0],'context_aware'),'gpt',kind)
                self.assertEqual(result['prediction'],0)
                self.assertEqual(result['returned_model'],'mock-gpt-snapshot')
        self.assertEqual(captured[0]['max_tokens'],512)
        self.assertEqual(captured[1]['max_tokens'],1024)
        self.assertNotIn('response_format',captured[0])
        self.assertEqual(captured[1]['response_format'],{'type':'json_object'})
        self.assertIn('Figure caption',captured[0]['messages'][0]['content'][0]['text'])
        self.assertEqual(captured[0]['temperature'],1.0)

ORIGINAL_STAGE=eb.call_stage
if __name__=='__main__':unittest.main()
