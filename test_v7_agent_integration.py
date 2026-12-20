"""End-to-end Agent entry integration tests, API/CV extraction mocked only."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from detection import v7, v7_agent_experiment as agent, sample_manager as sm
from detection.benchmark import read_jsonl
from test_v7 import raw

class AgentIntegration(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.enterContext(patch.object(sm,'SET_DIR',self.root/'sets'))
        self.enterContext(patch.object(agent,'OUT',self.root/'out'))
        self.enterContext(patch.object(agent,'model_settings',return_value=('key','url','gpt-4.1')))
        self.detect=self.enterContext(patch.object(agent,'detect',side_effect=self.fake_detect))
        self.extract=self.enterContext(patch('detection.v7_tools.extract',side_effect=self.fake_extract))
    def fake_detect(self,sample,provider,mode):
        # Mode-specific allowlist: no label/generator/paper ID reaches the VLM.
        self.assertIn(mode,v7.INPUT_MODES)
        self.assertEqual(set(sample),{'image_path'} if mode=='image_only' else {'image_path','caption','context'})
        if mode=='context_aware':
            self.assertTrue(sample['caption'].startswith('Figure '))
            self.assertTrue(sample['context'].startswith('Method '))
        return {'prediction':0,'confidence':.6,'provider':provider,'model':'gpt-4.1','input_mode':mode,
                'prompt_version':agent.BASE_VERSION,'prompt_hash':agent.BASE_HASH,
                'api_calls':1,'prompt_tokens':100,'completion_tokens':20,'reasoning':'mock'}
    def fake_extract(self,path,schema):
        return raw(int(Path(path).stem[-1]))
    def rows(self,dataset='A',offset=0,n=15):
        rows=[]
        for i in range(n):
            for label in (0,1):
                p=self.root/f'{dataset}_{offset+i}_{label}.png'
                Image.new('RGB',(24,24),((offset+i)%255,label*100,50 if dataset=='B' else 0)).save(p)
                rows.append({'image_id':f'{dataset}_{offset+i}_{label}','dataset':dataset,'label':label,
                             'paper_id':f'paper_{offset+i}','candidate_id':f'candidate_{offset+i}',
                             'image_path':str(p),'generator':'gpt' if label else None,
                             'mode':'text' if label else None,'label_basis':'synthetic_test',
                             'caption':f'Figure {offset+i}', 'context':f'Method {offset+i}'})
        sid=sm.freeze(rows,'full',source=dataset)['sample_set_id']
        return sm.samples_for(sid)
    def test_direct_agent_full_and_auto_baseline(self):
        samples=self.rows()
        rows,m,folder=agent.run(samples,'gpt','image_only','full','new_agent')
        self.assertEqual(len(rows),len(samples))
        self.assertEqual(self.detect.call_count,len(samples))
        self.assertEqual(self.extract.call_count,len(samples))
        self.assertEqual(m['full_sample']['accuracy'],1.)
        self.assertEqual(m['v7_report']['metrics']['baseline']['accuracy'],.5)
        self.assertEqual(m['evaluation_audit']['mode'],'development_oof')
        self.assertTrue(all('decision' in r['agent_trace'] and r['fold'] is not None for r in rows))
        self.assertTrue(all(len(r['agent_trace']['decision']['evidence_contributions'])==6 for r in rows))
        self.assertEqual(len(read_jsonl(folder/'predictions.jsonl')),len(samples))
        c=v7.load_json(folder/'config.json')
        self.assertEqual(c['method'],'multi_agent')
        self.assertEqual(c['prompt_version'],agent.AGENT_VERSION)
        self.assertEqual(c['v7_baseline_run'],'new_agent_baseline')
        self.assertTrue((agent.OUT/'runs'/c['v7_baseline_run']/'predictions.jsonl').is_file())
        self.assertTrue((agent.OUT/'v7_agent_runs'/'new_agent'/'frozen_model.json').is_file())
        # A/B cache resume — no new calls and no duplicate predictions.
        agent.run(samples,'gpt','image_only','full','new_agent')
        self.assertEqual(self.detect.call_count,len(samples))
        self.assertEqual(self.extract.call_count,len(samples))
        self.assertEqual(len(read_jsonl(folder/'predictions.jsonl')),len(samples))
    def test_batch_ablation_shares_one_capture(self):
        s=self.rows()
        result=agent.run_many(s,'gpt',agent.ABLATIONS,'batch')
        self.assertEqual(self.detect.call_count,len(s));self.assertEqual(self.extract.call_count,len(s))
        self.assertEqual(set(result),set(agent.ABLATIONS))
        configurations=[v7.load_json(x[2]/'config.json') for x in result.values()]
        self.assertEqual(len({c['v7_bundle_sha256'] for c in configurations}),1)
        self.assertEqual(result['tool_only'][1]['cost']['total_api_calls'],0)
        self.assertEqual(result['score_calibration'][1]['cost']['total_api_calls'],len(s))
    def test_failure_pause_resume_preserves_vlm(self):
        s=self.rows();original=self.extract.side_effect
        self.extract.side_effect=RuntimeError('simulated tool failure')
        rows,m,_=agent.run(s,'gpt','image_only','full','resume')
        self.assertEqual(rows,[])
        self.assertEqual(m['full_sample']['n'],len(s))
        self.assertEqual(m['execution']['success'],0)
        self.assertEqual(self.detect.call_count,3)
        self.assertFalse((agent.OUT/'runs'/'resume'/'predictions.jsonl').exists())
        self.extract.side_effect=original
        rows,m,_=agent.run(s,'gpt','image_only','full','resume')
        self.assertEqual(len(rows),len(s))
        self.assertEqual(self.detect.call_count,len(s)) # no repeat of 3 VLM calls
    def test_historical_baseline_no_new_api(self):
        s=self.rows();agent.run(s,'gpt','image_only','full','first')
        baseline=agent.OUT/'runs'/'first_baseline'
        self.assertIn('first_baseline',agent.matching_baselines(s,'gpt'))
        before=self.detect.call_count;before_cv=self.extract.call_count
        rows,m,_=agent.run(s,'gpt','image_only','full','reuse',baseline_path=baseline)
        self.assertEqual(self.detect.call_count,before)
        self.assertEqual(self.extract.call_count,before_cv+len(s))
        self.assertEqual(m['execution']['baseline_reused_images'],len(s))
        self.assertEqual(m['cost']['new_successful_api_calls_this_batch'],0)
    def test_strict_b_no_fit_preflight_and_overlap(self):
        a=self.rows();agent.run(a,'gpt','image_only','full','a')
        model=agent.OUT/'v7_agent_runs'/'a'/'frozen_model.json'
        b=self.rows('B',100)
        before=self.detect.call_count
        with self.assertRaises(ValueError):agent.run(b,'gpt','image_only','full','b_missing')
        self.assertEqual(self.detect.call_count,before)
        self.assertIn('a',agent.compatible_models(b,'gpt',v7.NATIVE))
        with patch.object(v7,'fit_params',side_effect=AssertionError('B must never fit')):
            rows,m,_=agent.run(b,'gpt','image_only','full','b',frozen_model_path=model)
        self.assertEqual(len(rows),len(b))
        self.assertEqual(m['evaluation_audit']['mode'],'dataset_b_frozen_test')
        overlapping=self.rows('B',0);before=self.detect.call_count
        with self.assertRaisesRegex(ValueError,'paper_id'):
            agent.run(overlapping,'gpt','image_only','full','overlap',frozen_model_path=model)
        self.assertEqual(self.detect.call_count,before)
    def test_require_frozen_and_config_conflict(self):
        a=self.rows()
        with self.assertRaises(ValueError):agent.run(a[:-1],'gpt','image_only','full','unfrozen')
        self.assertEqual(self.detect.call_count,0)
        agent.run(a,'gpt','image_only','full','config')
        before=self.detect.call_count
        with self.assertRaises(ValueError):agent.run(a,'gpt','image_only','full','config',schema=v7.CONTROLLED)
        self.assertEqual(before,self.detect.call_count)
        with self.assertRaises(ValueError):agent.run(a,'gpt','invalid_mode','full','wrong_mode')

    def test_context_aware_full_batch_resume_and_mode_isolation(self):
        a=self.rows();mode='context_aware'
        result=agent.run_many(a,'gpt',agent.ABLATIONS,'caption_run',input_mode=mode)
        self.assertEqual(self.detect.call_count,len(a))
        self.assertEqual(self.extract.call_count,len(a))
        for args in self.detect.call_args_list:
            payload,provider,m=args.args
            self.assertEqual(m,mode); self.assertEqual(set(payload),{'image_path','caption','context'})
        for rows,metrics,folder in result.values():
            self.assertEqual(len(rows),len(a))
            self.assertEqual(v7.load_json(folder/'config.json')['input_mode'],mode)
            self.assertTrue(all(r['input_mode']==mode for r in rows))
        stage=agent.OUT/'v7_agent_runs'/'caption_run'
        model=v7.load_json(stage/'frozen_model.json')
        bundle=v7.load_json(stage/'bundle.json')
        self.assertEqual(model['baseline']['input_mode'],mode)
        self.assertTrue(all(v7.HASH.fullmatch(r['context_input_sha256']) for r in bundle['rows']))
        self.assertNotIn('caption_run_baseline',agent.matching_baselines(a,'gpt','image_only'))
        self.assertIn('caption_run_baseline',agent.matching_baselines(a,'gpt',mode))
        agent.run(a,'gpt',mode,'full','caption_run')
        self.assertEqual(self.detect.call_count,len(a))
        with self.assertRaises(ValueError):agent.run(a,'gpt','image_only','full','caption_run')
        self.assertEqual(self.detect.call_count,len(a))

    def test_context_aware_history_text_mismatch_rejected(self):
        a=self.rows();mode='context_aware'
        agent.run(a,'gpt',mode,'full','caption_first')
        baseline=agent.OUT/'runs'/'caption_first_baseline'
        calls=self.detect.call_count
        agent.run(a,'gpt',mode,'full','caption_reuse',baseline_path=baseline)
        self.assertEqual(self.detect.call_count,calls)
        with self.assertRaises(ValueError):agent.run(a,'gpt','image_only','full','wrong_history',baseline_path=baseline)
        rows=read_jsonl(baseline/'predictions.jsonl')
        rows[0]['caption']='altered caption'
        (baseline/'predictions.jsonl').write_text(''.join(v7.stable_json(r)+'\n' for r in rows),encoding='utf-8')
        self.assertNotIn('caption_first_baseline',agent.matching_baselines(a,'gpt',mode))
        with self.assertRaises(ValueError):agent.run(a,'gpt',mode,'full','wrong_caption',baseline_path=baseline)
        self.assertEqual(self.detect.call_count,calls)

    def test_context_aware_B_uses_only_matching_frozen_model(self):
        a=self.rows();mode='context_aware'
        agent.run(a,'gpt',mode,'full','context_a')
        model=agent.OUT/'v7_agent_runs'/'context_a'/'frozen_model.json'
        b=self.rows('B',100);calls=self.detect.call_count
        self.assertNotIn('context_a',agent.compatible_models(b,'gpt',v7.NATIVE,'image_only'))
        self.assertIn('context_a',agent.compatible_models(b,'gpt',v7.NATIVE,mode))
        with self.assertRaises(ValueError):agent.run(b,'gpt','image_only','full','b_wrong_mode',frozen_model_path=model)
        self.assertEqual(self.detect.call_count,calls)
        with patch.object(v7,'fit_params',side_effect=AssertionError('B must never fit')):
            rows,metrics,_=agent.run(b,'gpt',mode,'full','b_context',frozen_model_path=model)
        self.assertEqual(len(rows),len(b))
        self.assertEqual(metrics['v7_report']['baseline_config']['input_mode'],mode)
        self.assertEqual(metrics['evaluation_audit']['mode'],'dataset_b_frozen_test')

if __name__=='__main__':unittest.main()
