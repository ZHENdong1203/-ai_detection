"""V8 integration: actual immutable manifests, local tools and grouped fitting;
provider API and V7 core evidence mocked (no network cost).
"""
import json
import tempfile
import unittest
import sys
from types import SimpleNamespace,ModuleType
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageDraw
import numpy as np
from detection import v7,v8_agent as ctrl,v8_tools as tools,v8_fusion as fuse,v8_agent_experiment as run,sample_manager as sm
from detection.benchmark import read_jsonl
from test_v7 import raw

class V8Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.enterContext(patch.object(sm,'SET_DIR',self.root/'sets'))
        self.enterContext(patch.object(run,'OUT',self.root/'out'))
        self.enterContext(patch.object(run,'model_settings',return_value=('k','url','mock-model')))
        self.detect=self.enterContext(patch.object(run,'detect',side_effect=self.fake_detect))
        self.extract=self.enterContext(patch('detection.v7_tools.extract',side_effect=lambda path,schema:raw(int(Path(path).stem[-1]))))
        self.agent=self.enterContext(patch.object(ctrl,'call_model',side_effect=self.fake_agent))
        self.tool=self.enterContext(patch.object(tools,'execute',wraps=tools.execute))
    def fake_detect(self,sample,provider,mode):
        self.assertEqual(set(sample),{'image_path'} if mode=='image_only' else {'image_path','caption','context'})
        return {'prediction':0,'confidence':.6,'provider':provider,'model':'mock-model','input_mode':mode,
                'prompt_version':run.BASE_VERSION,'prompt_hash':run.BASE_HASH,'api_calls':1,
                'prompt_tokens':10,'completion_tokens':5,'reasoning':'uncertain'}
    def fake_agent(self,kind,obs,sample,provider):
        self.assertIn(set(sample),({'image_path'},{'image_path','caption','context'}))
        self.assertFalse({'label','image_id','paper_id','candidate_id','generator','image_path','sample_set_id'}&set(obs))
        if kind=='plan':
            self.assertEqual(obs['optional_measurements'],{})
            # Different observed pixel evidence -> distinct tool plans.
            metric=obs['core_visual_features']['flat_fill_residual_mean']
            selected='color' if metric<.5 else 'texture'
            decision={'tools':[selected],'need_review':True,'reason':'test selected by observed feature'}
        else:
            avail=obs['available_tools']
            if avail:
                decision={'action':'inspect','tool':avail[-1],'ai_score':.5,'reason':'test further evidence'}
            else:decision={'action':'finish','tool':None,'ai_score':.6,'reason':'test finish'}
        return {'decision':decision,'provider':provider,'model':'mock-model','raw_response':json.dumps(decision),'api_calls':1,'prompt_tokens':8,'completion_tokens':4,'latency_s':.01}
    def samples(self,dataset='A',offset=0,n=15):
        rows=[]
        for i in range(n):
            for label in (0,1):
                p=self.root/f'{dataset}_{offset+i}_{label}.png'
                img=Image.new('RGB',(40,40),((offset+i)%255,label*100,50 if dataset=='B' else 0))
                ImageDraw.Draw(img).line((3,3,35,34),fill=(255,255,255),width=2);img.save(p)
                rows.append({'image_id':f'{dataset}_{offset+i}_{label}','dataset':dataset,'label':label,
                             'paper_id':f'paper_{offset+i}','candidate_id':f'candidate_{offset+i}',
                             'image_path':str(p),'generator':'gpt' if label else None,'mode':'text' if label else None,
                             'label_basis':'synthetic_test','caption':f'Figure {offset+i}', 'context':f'Method {offset+i}'})
        return sm.samples_for(sm.freeze(rows,'full',source=dataset)['sample_set_id'])
    def test_batch_ablation_real_dynamic_trace_and_exact_v7_control(self):
        s=self.samples()
        out=run.run_many(s,'gpt',run.ABLATIONS,'batch')
        self.assertEqual(set(out),set(run.ABLATIONS))
        self.assertEqual(self.detect.call_count,len(s))
        self.assertEqual(self.extract.call_count,len(s))
        plan_count=sum(c.args[0]=='plan' for c in self.agent.call_args_list)
        self.assertEqual(plan_count,len(s))
        self.assertEqual(len({(c.args[0],str(c.args[1])) for c in self.tool.call_args_list}),self.tool.call_count)
        for i,(full,without_plan,without_review,fixed,v7r) in enumerate(zip(out['full'][0],out['no_planning'][0],out['no_reflection'][0],out['fixed_tools'][0],out['v7'][0])):
            self.assertEqual(len({r['image_id'] for r in (full,without_plan,without_review,fixed,v7r)}),1)
            self.assertEqual(full['planning_calls'],1);self.assertEqual(full['review_calls'],2)
            self.assertEqual(full['optional_tool_calls'],2)
            self.assertEqual(without_plan['planning_calls'],0);self.assertEqual(without_plan['review_calls'],1)
            self.assertEqual(without_review['review_calls'],0);self.assertEqual(without_review['optional_tool_calls'],1)
            self.assertEqual(fixed['review_calls'],0);self.assertEqual(fixed['planning_calls'],0)
            self.assertEqual(v7r['optional_tool_calls'],0);self.assertEqual(v7r['api_calls'],1)
            self.assertIsNone(without_review['agent_trace']['fusion_features']['review.ai_score'])
            self.assertEqual(full['v7_anchor_score'],v7r['ai_score'])
            self.assertEqual(full['agent_trace']['planning'],without_review['agent_trace']['planning'])
            self.assertEqual(full['agent_trace']['tools'][0],without_review['agent_trace']['tools'][0])
        self.assertGreater(len({tuple(r['agent_trace']['planning']['decision']['tools']) for r in out['full'][0]}),1)
        stage=run.OUT/'v8_agent_runs'/'batch'
        obj=v7.load_json(stage/'bundle.json')
        _,reference=v7.oof(obj['core'])
        self.assertEqual([r['ai_score'] for r in out['v7'][0]],[r['ai_score'] for r in reference['v7_fusion']])
        self.assertTrue((stage/'metrics.csv').exists())
        self.assertTrue((stage/'paired_predictions.csv').exists())
        self.assertTrue((stage/'frozen_model.json').exists())
        self.assertTrue((run.OUT/'runs'/'batch_baseline'/'predictions.jsonl').exists())
        from detection.agent_run_catalog import discover_runs,v8_saved_status
        catalog=discover_runs(run.OUT/'runs')
        self.assertEqual(catalog['batch']['version'],'V8')
        self.assertEqual(catalog['batch_v7']['version'],'V8')
        self.assertIsNone(catalog['batch_baseline']['version'])
        published=v8_saved_status(run.OUT,'batch')
        self.assertEqual(published['evidence_complete'],len(s))
        self.assertIn('batch',published['saved'])
        self.assertFalse(published['missing'])
        # Simulate a checkpoint created by the previous, deeply nested Windows layout.
        from detection.portable_paths import flat_checkpoint
        iid=sorted(r['image_id'] for r in s)[0]
        path=flat_checkpoint(stage,iid,'base')
        legacy=stage/'checkpoints'/v7.digest(iid)/(v7.digest('base')+'.json')
        legacy.parent.mkdir(parents=True);path.replace(legacy)
        api_before=self.agent.call_count;cv_before=self.tool.call_count
        resumed=run.run_many(s,'gpt',run.ABLATIONS,'batch')
        self.assertTrue(path.is_file())
        # The unified comparison consumes real V8 output without changing the sample set.
        from detection.enhanced_baseline import compare_frozen
        table,a,_=compare_frozen(s,{'baseline':run.OUT/'runs'/'batch_baseline','v8':out['full'][2],'v7':out['v7'][2]},'image_only')
        self.assertEqual(len(a['common']),len(s))
        self.assertEqual(len(table),3)
        self.assertEqual(self.agent.call_count,api_before);self.assertEqual(self.tool.call_count,cv_before)
        self.assertEqual(resumed['full'][1]['execution']['new_model_steps_this_invocation'],0)
        self.assertEqual(resumed['full'][1]['execution']['cumulative_unique_successful_steps'],out['full'][1]['execution']['cumulative_unique_successful_steps'])
    def test_high_confidence_stop_and_no_extra_evidence_restores_v7(self):
        s=self.samples()
        def confident(sample,provider,mode):
            r=self.fake_detect(sample,provider,mode);r['confidence']=.95;return r
        self.detect.side_effect=confident
        def plan(kind,obs,payload,provider):
            self.assertEqual(kind,'plan')
            return {'decision':{'tools':[],'need_review':False,'reason':'sufficient evidence'},'provider':provider,'model':'mock-model','api_calls':1,'latency_s':0}
        self.agent.side_effect=plan
        out=run.run_many(s,'gpt',['full'],'stop')
        self.assertEqual(self.agent.call_count,len(s))
        self.assertEqual(self.tool.call_count,0)
        self.assertEqual([r['ai_score'] for r in out['full'][0]],[r['ai_score'] for r in out['v7'][0]])
        self.assertTrue(all(r['review_calls']==0 for r in out['full'][0]))
    def test_pause_and_resume_after_tool_failure(self):
        s=self.samples();original=self.tool.side_effect
        self.tool.side_effect=RuntimeError('tool error')
        out=run.run_many(s,'gpt',['full'],'paused')
        self.assertEqual(out['full'][0],[]);self.assertEqual(self.detect.call_count,3)
        self.assertFalse((run.OUT/'runs'/'paused'/'predictions.jsonl').exists())
        self.tool.side_effect=original
        rows,m,_=run.run(s,'gpt','image_only','full','paused')
        self.assertEqual(len(rows),len(s));self.assertEqual(self.detect.call_count,len(s))
        self.assertEqual(m['full_sample']['n'],len(s))
    def test_context_input_and_history_text_isolation(self):
        s=self.samples()
        out=run.run_many(s,'gpt',['full'],'context',input_mode='context_aware')
        self.assertTrue(all(set(c.args[2])=={'image_path','caption','context'} for c in self.agent.call_args_list))
        hist=run.OUT/'runs'/'context_baseline'
        n=self.detect.call_count
        reused=run.run_many(s,'gpt',['full'],'reused_context',baseline_path=hist,input_mode='context_aware')
        self.assertEqual(self.detect.call_count,n)
        self.assertEqual(reused['full'][1]['execution']['baseline_reused_images'],len(s))
        self.assertNotIn('context_baseline',run.matching_baselines(s,'gpt','image_only'))
        with self.assertRaises(ValueError):
            run.run_many(s,'gpt',['full'],'wrong_context',baseline_path=hist,input_mode='image_only')
        self.assertEqual(self.detect.call_count,n)
    def test_verified_historical_image_only_migration(self):
        s=self.samples();run.run_many(s,'gpt',['v7'],'history')
        fresh=[{**r,'context':r['context']+' additional original text'} for r in s]
        new=sm.samples_for(sm.freeze(fresh,'full',source='A')['sample_set_id'])
        self.assertNotEqual(s[0]['sample_set_id'],new[0]['sample_set_id'])
        self.assertIn('history_baseline',run.matching_baselines(new,'gpt','image_only'))
        n=self.detect.call_count
        out=run.run_many(new,'gpt',['v7'],'migration',baseline_path=run.OUT/'runs'/'history_baseline')
        self.assertEqual(self.detect.call_count,n)
        self.assertEqual(out['v7'][1]['execution']['baseline_reused_images'],len(new))
        self.assertEqual(len(out['v7'][0]),len(new))
    def test_dataset_b_only_frozen_model_and_no_fit(self):
        a=self.samples();run.run_many(a,'gpt',['full'],'a')
        b=self.samples('B',100);p=run.OUT/'v8_agent_runs'/'a'/'frozen_model.json'
        before=self.detect.call_count
        with self.assertRaises(ValueError):run.run_many(b,'gpt',['full'],'b_missing')
        self.assertEqual(self.detect.call_count,before)
        self.assertIn('a',run.compatible_models(b,'gpt',v7.NATIVE,'image_only',['full']))
        with self.assertRaises(ValueError):run.run_many(b,'gpt',run.ABLATIONS,'wrong_variants',frozen_model_path=p)
        with patch.object(v7,'fit_params',side_effect=AssertionError('B must not fit')),patch.object(fuse,'fit_residual',side_effect=AssertionError('B must not fit')):
            out=run.run_many(b,'gpt',['full'],'b',frozen_model_path=p)
        self.assertEqual(out['full'][1]['evaluation_audit']['mode'],'dataset_b_frozen_test')
        self.assertEqual(len(out['full'][0]),len(b))
        import shutil
        shutil.rmtree(run.OUT/'runs'/'b')
        before=self.detect.call_count
        with patch.object(v7,'fit_params',side_effect=AssertionError('B must not fit')),patch.object(fuse,'fit_residual',side_effect=AssertionError('B must not fit')):
            restored=run.publish_saved_run('b')
        self.assertEqual(out['full'][0],restored['full'][0])
        self.assertEqual(self.detect.call_count,before)
        overlap=self.samples('B',0)
        with self.assertRaises(ValueError):run.run_many(overlap,'gpt',['full'],'overlap',frozen_model_path=p)
    def test_offline_publish_stage_only_preserves_predictions_and_zero_calls(self):
        import shutil
        s=self.samples()
        original=run.run_many(s,'gpt',['full'],'recover')
        stage=run.OUT/'v8_agent_runs'/'recover'
        baseline=run.OUT/'runs'/'recover_baseline'
        full=run.OUT/'runs'/'recover'
        v7folder=run.OUT/'runs'/'recover_v7'
        expected=read_jsonl(full/'predictions.jsonl')
        old_report=(stage/'report.json').read_bytes()
        old_baseline={f.name:f.read_bytes() for f in baseline.iterdir()}
        shutil.rmtree(full);shutil.rmtree(v7folder)
        self.assertFalse(full.exists())
        full.mkdir()  # tolerate an empty directory left by a failed publication
        # The current .env and active manifest need not match the original run.
        with patch.object(run,'model_settings',side_effect=AssertionError('must not read current model')), \
             patch.object(run,'detect',side_effect=AssertionError('must not call model')), \
             patch.object(ctrl,'call_model',side_effect=AssertionError('must not call agent')), \
             patch.object(run,'_core_state',side_effect=AssertionError('must not remeasure')), \
             patch.object(tools,'execute',side_effect=AssertionError('must not run tool')):
            restored=run.publish_saved_run('recover')
        self.assertEqual(read_jsonl(full/'predictions.jsonl'),expected)
        self.assertEqual(restored['full'][1]['execution']['new_model_steps_this_invocation'],0)
        self.assertEqual(restored['full'][1]['execution']['new_local_tool_steps'],0)
        self.assertEqual(old_report,(stage/'report.json').read_bytes())
        self.assertEqual(old_baseline,{f.name:f.read_bytes() for f in baseline.iterdir()})
        self.assertEqual(v7.load_json(stage/'publish_status.json')['new_api_attempts'],0)
        from detection.agent_run_catalog import discover_runs
        self.assertEqual(discover_runs(run.OUT/'runs')['recover']['version'],'V8')
    def test_offline_publish_before_fusion_only_step_cache(self):
        import shutil
        s=self.samples();original=run.run_many(s,'gpt',['full'],'stage_only')
        stage=run.OUT/'v8_agent_runs'/'stage_only'
        expected=original['full'][0]
        for folder in ['stage_only','stage_only_v7','stage_only_baseline']:
            shutil.rmtree(run.OUT/'runs'/folder)
        for name in ('status.json','bundle.json','frozen_model.json','report.json','metrics.csv','paired_predictions.csv'):
            (stage/name).unlink()
        before=(self.detect.call_count,self.agent.call_count,self.tool.call_count,self.extract.call_count)
        result=run.publish_saved_run('stage_only')
        self.assertEqual(expected,result['full'][0])
        self.assertEqual(before,(self.detect.call_count,self.agent.call_count,self.tool.call_count,self.extract.call_count))
        self.assertTrue((stage/'report.json').is_file())
        self.assertTrue((stage/'frozen_model.json').is_file())
    def test_offline_publish_missing_cache_fails_without_api_or_partial_outputs(self):
        from detection.portable_paths import flat_checkpoint
        import shutil
        s=self.samples();run.run_many(s,'gpt',['full'],'missing')
        stage=run.OUT/'v8_agent_runs'/'missing'
        for folder in ['missing','missing_v7','missing_baseline']:
            shutil.rmtree(run.OUT/'runs'/folder)
        status=(stage/'status.json').read_bytes()
        flat_checkpoint(stage,sorted(r['image_id'] for r in s)[0],'base').unlink()
        before=(self.detect.call_count,self.agent.call_count,self.tool.call_count,self.extract.call_count)
        with self.assertRaisesRegex(ValueError,'离线发布缺少步骤缓存'):
            run.publish_saved_run('missing')
        self.assertEqual(before,(self.detect.call_count,self.agent.call_count,self.tool.call_count,self.extract.call_count))
        self.assertFalse((run.OUT/'runs'/'missing').exists())
        self.assertEqual(status,(stage/'status.json').read_bytes())
    def test_offline_publish_historical_baseline_without_source_dir(self):
        import shutil
        s=self.samples();run.run_many(s,'gpt',['v7'],'original_source')
        path=run.OUT/'runs'/'original_source_baseline'
        original=run.run_many(s,'gpt',['full'],'reused_publish',baseline_path=path)
        shutil.rmtree(path)
        shutil.rmtree(run.OUT/'runs'/'reused_publish')
        before=(self.detect.call_count,self.agent.call_count,self.tool.call_count)
        restored=run.publish_saved_run('reused_publish')
        self.assertEqual(before,(self.detect.call_count,self.agent.call_count,self.tool.call_count))
        self.assertEqual(original['full'][0],restored['full'][0])
    def test_reject_invalid_tool_actions_and_features(self):
        for raw in ['{"tools":["shell"],"need_review":false,"reason":"x"}',
                    '{"tools":["color","color"],"need_review":false,"reason":"x"}',
                    '{"tools":["color","texture","structure"],"need_review":true,"reason":"x"}']:
            with self.assertRaises(ValueError):ctrl.parse_plan(raw)
        with self.assertRaises(ValueError):
            ctrl.parse_review('{"action":"inspect","tool":"color","ai_score":0.5,"reason":"x"}',[])
        with self.assertRaises(ValueError):
            ctrl.parse_review('{"action":"finish","tool":null,"ai_score":2,"reason":"x"}',[])
        feature={k:None for k in fuse.NUMERIC_NAMES};feature['review.ai_score']=.9
        with self.assertRaises(ValueError):fuse.validate_features(feature,'no_reflection')
    def test_frozen_enforcement_and_cache_tamper(self):
        s=self.samples()
        with self.assertRaises(ValueError):run.run_many(s[:-1],'gpt',['full'],'subset')
        self.assertEqual(self.detect.call_count,0)
        run.run_many(s,'gpt',['v7'],'tamper')
        stage=run.OUT/'v8_agent_runs'/'tamper'
        for p in (stage/'checkpoints').glob('*.json'):
            obj=v7.load_json(p)
            if obj['step']=='base':
                obj['payload']['row']['confidence']=.99;v7.write_json(p,obj)
                break
        out=run.run_many(s,'gpt',['v7'],'tamper')
        self.assertEqual(out['v7'][0],[])
        self.assertTrue(any('缓存校验' in f['error'] for f in out['v7'][1]['execution']['failures']))
    def test_actual_tools_and_missing_masks(self):
        p=self.root/'real.png';im=Image.new('RGB',(120,80),'white')
        d=ImageDraw.Draw(im);d.rectangle((10,10,65,65),fill='blue');d.line((10,20,110,20),fill='black',width=3);im.save(p)
        for name in tools.TOOL_NAMES:
            value=tools.execute(name,p)
            self.assertEqual(set(value),set(tools.TOOL_FIELDS[name]))
            self.assertTrue(all(x is None or 0<=x<=1 for x in value.values()))
        empty=np.full((2,len(fuse.NUMERIC_NAMES)),np.nan)
        self.assertFalse(np.any(fuse.design(empty,*fuse.normalization(empty))))

class V8ProtocolTests(unittest.TestCase):
    def test_actual_client_wrapper_only_allowed_observations_and_image(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'private_filename.png';Image.new('RGB',(12,12),'white').save(path)
            captured=[]
            replies=iter([
                '{"tools":["color"],"need_review":true,"reason":"needs evidence"}',
                '{"action":"finish","tool":null,"ai_score":0.52,"reason":"measured"}',
            ])
            def create(**kwargs):
                captured.append(kwargs)
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(replies)))],
                                       usage=SimpleNamespace(prompt_tokens=11,completion_tokens=4))
            mod=ModuleType('openai')
            mod.OpenAI=lambda **kwargs:SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            with patch.dict(sys.modules,{'openai':mod}),patch.object(ctrl,'model_settings',return_value=('key','url','mock')):
                plan=ctrl.call_model('plan',{'initial_ai_score':.4,'registered_tools':tools.DESCRIPTIONS},{'image_path':str(path)},'gpt')
                rev=ctrl.call_model('review',{'available_tools':[]},{'image_path':str(path),'caption':'Figure caption','context':'Original text'},'qwen')
                with self.assertRaises(ValueError):
                    ctrl.call_model('plan',{}, {'image_path':str(path),'label':1},'gpt')
            self.assertEqual(plan['decision']['tools'],['color']);self.assertEqual(rev['decision']['action'],'finish')
            first=captured[0]['messages'][1]['content'];second=captured[1]['messages'][1]['content']
            self.assertEqual(len(first),1);self.assertEqual(len(second),2)
            self.assertNotIn('paper_text',first[0]['text']);self.assertIn('Original text',second[0]['text'])
            self.assertTrue(second[1]['image_url']['url'].startswith('data:image/jpeg;base64,'))
            self.assertNotIn('private_filename',json.dumps(captured))
            self.assertNotIn('image_path',json.dumps(captured))

if __name__=='__main__':unittest.main()
