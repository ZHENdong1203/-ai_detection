"""V8.2 offline tests with real frozen manifests and actual grouped fitting."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
from detection import v7, v8_agent as old_ctrl, v8_agent_experiment as old, v82_agent as ctrl, v82_fusion as fusion, v82_agent_experiment as runner, sample_manager as sm
from test_v7 import raw
from detection import human_evidence_knowledge as knowledge, annotation_workflow as aw
from types import SimpleNamespace

REAL_CALL=ctrl.call_model

class V82Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.enterContext(patch.object(sm,'SET_DIR',self.root/'sets'))
        self.enterContext(patch.object(runner,'OUT',self.root/'out'))
        self.enterContext(patch.object(old,'model_settings',return_value=('k','url','mock-model')))
        self.detect=self.enterContext(patch.object(old,'detect',side_effect=self.fake_detect))
        self.enterContext(patch('detection.v7_tools.extract',side_effect=lambda path,schema:raw(int(Path(path).stem[-1]))))
        self.calls=self.enterContext(patch.object(ctrl,'call_model',side_effect=self.model_call))
        self.enterContext(patch.object(knowledge,'OUT',self.root/'out'))
        self.enterContext(patch.object(aw,'ROOT',self.root/'annotations'))
    def fake_detect(self,sample,provider,mode):
        self.assertIn(set(sample),({'image_path'},{'image_path','caption','context'}))
        return {'prediction':0,'confidence':.85,'provider':provider,'model':'mock-model','input_mode':mode,
                'prompt_version':old.BASE_VERSION,'prompt_hash':old.BASE_HASH,'api_calls':1,'prompt_tokens':10,'completion_tokens':5,'reasoning':'initial'}
    def output(self,d,provider):
        return {'decision':d,'provider':provider,'model':'mock-model','raw_response':json.dumps(d),'api_calls':1,'prompt_tokens':8,'completion_tokens':4,'latency_s':.01}
    def model_call(self,kind,obs,sample,provider,profile):
        self.assertIn(set(sample),({'image_path'},{'image_path','caption','context'}))
        self.assertNotIn('label',obs)
        if kind=='plan':
            d={'tools':['color'] if profile is not None else ['structure'],'need_review':False,'reason':'observed gap'}
            if profile is not None:d['evidence_needs']=['V7']
        else:
            self.assertEqual(set(obs),set(ctrl.PROTOCOL['blind_fields']))
            self.assertFalse({'initial_ai_score','initial_prediction','initial_reasoning','gate_reasons','label','anchor_score'}&set(obs))
            d={'action':'inspect' if obs['available_tools'] else 'finish','tool':obs['available_tools'][0] if obs['available_tools'] else None,
               'ai_score':.7,'uncertainty':.2,'human_evidence':['straight lines'],'ai_evidence':['local texture'],'reason':'independent'}
        if profile is not None:
            d['evidence_checks']={'V7':{'status':'present','observation':'local texture','location':'center'}}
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
        self.assertEqual(self.detect.call_count,30);self.assertEqual(sum(c.args[0]=='plan' for c in self.calls.call_args_list),60)
        self.assertGreater(sum(c.args[0]=='review' for c in self.calls.call_args_list),0)
        for a,b,c in zip(out['full'][0],out['no_reflection'][0],out['no_conflict_gate'][0]):
            self.assertEqual(a['image_id'],b['image_id']);self.assertEqual(a['fold'],b['fold'])
            self.assertEqual(b['review_calls'],0);self.assertIsNone(b['agent_trace']['fusion_features']['review.ai_score'])
            self.assertEqual(c['review_calls'],0)
            self.assertLessEqual(a['optional_tool_calls'],2)
            self.assertIn('V7',a['agent_trace']['human_evidence']['planner_checks'])
        for row in out['no_human_evidence'][0]:
            self.assertEqual(row['agent_trace']['human_evidence']['planner_checks'],{})
            self.assertEqual(row['agent_trace']['human_evidence']['review_checks'],{})
            self.assertFalse(row['agent_trace']['human_evidence']['enabled'])
            self.assertEqual(row['agent_trace']['planning']['decision']['tools'],['structure'])
        self.assertTrue(all(a['v7_anchor_score']==b['v7_anchor_score'] for a,b in zip(out['full'][0],out['no_human_evidence'][0])))

        self.assertTrue(all(r['v7_anchor_score']==s['ai_score'] for r,s in zip(out['full'][0],out['v7'][0])))
        stage=runner.OUT/runner.STAGE_DIR/'batch'
        self.assertTrue((stage/'frozen_model.json').is_file())
        saved=out['full'][0]
        before=(self.detect.call_count,self.calls.call_count)
        # Delete result publication, not evidence. Offline restore must not call any provider.
        import shutil
        shutil.rmtree(runner.OUT/'runs'/'batch')
        restored=runner.publish_saved_run('batch')
        self.assertEqual(saved,restored['full'][0]);self.assertEqual(before,(self.detect.call_count,self.calls.call_count))
        # Frozen independent B must use exactly the stored A model, with no source overlap.
        b=runner.run_many(self.samples('B',100),'gpt',('full',),'heldout',frozen_model_path=stage/'frozen_model.json')
        self.assertEqual(len(b['full'][0]),30)
        self.assertTrue(all(r['fold'] is None for r in b['full'][0]))
    def test_configurable_off_avoids_annotation_io_and_recovers(self):
        samples=self.samples()
        # A disabled run must not fail because local annotation files are absent/corrupt.
        with patch.object(knowledge,'build',side_effect=AssertionError('human annotations must not be read')) as build:
            out=runner.run_many(samples,'gpt',('no_human_evidence',),'without')
            build.assert_not_called()
            self.assertEqual(set(out),{'v7','no_human_evidence'})
            rows,metrics,folder=out['no_human_evidence']
            self.assertEqual(len(rows),len(samples))
            self.assertTrue(all(c.args[-1] is None for c in self.calls.call_args_list))
            self.assertTrue(all(not r['agent_trace']['human_evidence']['enabled'] for r in rows))
            self.assertEqual(metrics['v8_report']['human_evidence_knowledge']['mode'],'disabled')
            self.assertEqual(folder.name,'without_no_human_evidence')
            # New full runs must not overwrite disabled runs with the same ID.
            before=(self.detect.call_count,self.calls.call_count)
            with self.assertRaisesRegex(ValueError,'协议/配置'):
                runner.run_many(samples,'gpt',('full',),'without')
            # Explicitly recover only the generic variant with no extra model calls.
            import shutil
            shutil.rmtree(folder)
            restored=runner.publish_saved_run('without')
            self.assertEqual(restored['no_human_evidence'][0],rows)
            self.assertEqual(before,(self.detect.call_count,self.calls.call_count))
    def test_evidence_pair_read_only_report(self):
        from detection import simple_results as res
        from detection.paired_evaluation import full_metrics
        from detection.experiment import evaluate
        from copy import deepcopy
        samples=self.samples()
        out=runner.run_many(samples,'gpt',('no_human_evidence','full'),'paired')
        self.assertEqual(set(out),{'v7','no_human_evidence','full'})
        self.assertEqual(self.detect.call_count,len(samples))
        def entry(variant):
            rows,metrics,folder=out[variant]
            cfg=v7.load_json(folder/'config.json')
            return {'config':cfg,'name':folder.name,'folder':folder,'rows':{r['image_id']:r for r in rows},
                    'expected':{r['image_id']:r for r in samples},'samples':samples,'full':metrics['full_sample'],
                    'overall':metrics['overall'],'text_key':'','modified':1}
        on,off=entry('full'),entry('no_human_evidence')
        self.assertEqual(len(res.human_evidence_pairs([on,off],on)),1)
        effect=res.evidence_effect(on,off)
        self.assertAlmostEqual(effect['metrics']['accuracy']['delta'],on['full']['accuracy']-off['full']['accuracy'])
        self.assertEqual(effect['paired']['fixed']-effect['paired']['regressed'],round(effect['metrics']['accuracy']['delta']*len(samples)))
        # Synthetic counterfactual fixture: 2 fixed, 1 newly wrong, not selected by score.
        aa,bb=deepcopy(off),deepcopy(on)
        ids=sorted(aa['rows'])
        for i in ids:
            aa['rows'][i]['prediction']=aa['rows'][i]['label']
            bb['rows'][i]['prediction']=bb['rows'][i]['label']
        for i in ids[:2]:aa['rows'][i]['prediction']=1-aa['rows'][i]['label']
        bb['rows'][ids[2]]['prediction']=1-bb['rows'][ids[2]]['label']
        for e in (aa,bb):
            e['full']=full_metrics(list(e['rows'].values()),samples)
            e['overall']=evaluate(list(e['rows'].values()))['overall']
        fx=res.evidence_effect(bb,aa)
        self.assertEqual(fx['paired']['fixed'],2);self.assertEqual(fx['paired']['regressed'],1)
        self.assertEqual(fx['changed_predictions'],3)
        self.assertAlmostEqual(fx['metrics']['accuracy']['delta'],1/len(samples))
        # Reject different bundles, folds, anchor predictions, incomplete rows.
        wrong=deepcopy(off);wrong['config']['v8_bundle_sha256']='other'
        self.assertEqual(res.human_evidence_pairs([on,wrong]),[])
        wrong=deepcopy(off);wrong['rows'][ids[0]]['fold']=99
        self.assertEqual(res.human_evidence_pairs([on,wrong]),[])
        wrong=deepcopy(off);wrong['rows'][ids[0]]['v7_anchor_score']+=.1
        self.assertEqual(res.human_evidence_pairs([on,wrong]),[])
        wrong=deepcopy(off);wrong['rows'].pop(ids[0])
        self.assertEqual(res.human_evidence_pairs([on,wrong]),[])
    def test_profile_source_isolation(self):
        targets=self.samples();seed=targets[0]
        meta=[]
        # 5 safe source images guarantee one focused category; 4 distinct overlap modes.
        for i in range(9):
            im=self.root/f'annotated_{i}.png'
            Image.new('RGB',(40,32),(150+i,5,7)).save(im)
            row={'image_id':f'annotated_{i}','paper_id':f'safe_{i}','candidate_id':f'candidate_{i}',
                 'dataset':'A','split':'dev','image_path':str(im)}
            if i==5:row['image_id']=seed['image_id']
            if i==6:row['paper_id']=seed['paper_id']
            if i==7:row['candidate_id']=seed['candidate_id']
            if i==8:im.write_bytes(Path(seed['image_path']).read_bytes())
            meta.append(row)
            task=aw.task_id(row['image_id'])
            for reviewer in ('A01','A02'):
                aw.save('image_labels',{'record_id':task+reviewer,'task_id':task,'reviewer':reviewer,'status':'completed','human_prediction':'AI'})
                aw.save('visual_evidence',{'record_id':task+reviewer,'task_id':task,'reviewer':reviewer,'category':'V7','evidence_type':'anomaly','observation':'PRIVATE_ANNOTATION'})
        path=self.root/'dataset.jsonl'
        path.write_text('\n'.join(json.dumps(x) for x in meta),encoding='utf-8')
        p=knowledge.build(targets,path)
        self.assertEqual(p['source_count'],5)
        self.assertEqual(p['focused_dimensions'],['V7'])
        prompt=knowledge.guidance(p)
        self.assertIn('additional location-specific check',prompt)
        self.assertNotIn('PRIVATE_ANNOTATION',prompt)
        self.assertNotIn('annotated_0',prompt)
        self.assertNotIn('safe_0',prompt)
        with self.assertRaisesRegex(ValueError,'重叠'):
            knowledge.validate(p,[{**targets[0],'paper_id':'safe_0'}])
        with self.assertRaises(ValueError):
            knowledge.validate({**p,'focused_dimensions':[]},targets)
        # Run optional focus-only control. Profile is frozen, not rebuilt on resume.
        with patch.object(knowledge,'build',return_value=p):
            out=runner.run_many(targets,'gpt',runner.ALL_ABLATIONS,'with_focus')
        self.assertEqual(len(out['no_annotation_focus'][0]),30)
        self.assertFalse(out['no_annotation_focus'][0][0]['agent_trace']['human_evidence']['empirical_focus_enabled'])
        self.assertTrue(out['full'][0][0]['agent_trace']['human_evidence']['empirical_focus_enabled'])
        guided=[c.args[-1] for c in self.calls.call_args_list if c.args[0]=='plan' and c.args[-1] is not None]
        self.assertTrue(any(x['focused_dimensions']==['V7'] for x in guided))
        self.assertTrue(any(x['focused_dimensions']==[] for x in guided))
    def test_missing_profile_and_parser(self):
        p=knowledge.build(self.samples())
        self.assertEqual(p['mode'],'rubric_only')
        self.assertEqual(p['source_count'],0)
        parsed=knowledge.parse_observations({'evidence_checks':{'V1':{'status':'uncertain','observation':'blur'}}})
        self.assertEqual(parsed['V2']['status'],'not_assessed')
        with self.assertRaises(ValueError):knowledge.parse_observations({'evidence_checks':{'V1':{'status':'present','observation':''}}})
        with self.assertRaises(ValueError):knowledge.parse_observations({'evidence_checks':{'V9':{'status':'present','observation':'x'}}})
    def test_posthoc_positive_only(self):
        row=self.samples()[0]
        task=aw.task_id(row['image_id'])
        for reviewer in ('A01','A02'):
            aw.save('image_labels',{'record_id':task+reviewer,'task_id':task,'reviewer':reviewer,'status':'completed'})
            aw.save('visual_evidence',{'record_id':task+reviewer,'task_id':task,'reviewer':reviewer,'category':'V7','evidence_type':'anomaly'})
        out=knowledge.posthoc_positive_audit([{**row,'status':'ok','agent_trace':{'human_evidence':{'planner_checks':{'V7':{'status':'present'}}}}}])
        p=next(r for r in out['rows'] if r['stage']=='planner_checks' and r['dimension']=='V7')
        self.assertEqual(p['positive_match_all'],1)
        r=next(r for r in out['rows'] if r['stage']=='review_checks' and r['dimension']=='V7')
        self.assertEqual(r['not_assessed'],1)
        self.assertIsNone(r['positive_match_assessed'])
        self.assertEqual(out['matched_joint_images'],1)
    def test_serialized_prompt_boundaries(self):
        # Use the actual new API code, not the fixture mock: synthetic client only.
        import sys
        from unittest.mock import Mock
        # Grab the pre-patch function saved from module import below.
        profile=knowledge.build(self.samples())
        response={'tools':[],'need_review':False,'reason':'none','evidence_needs':[],'evidence_checks':{}}
        client=Mock()
        client.chat.completions.create.return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)))],usage=None)
        obs={'initial_ai_score':.1,'initial_prediction':'Human','initial_reasoning':'lines','core_visual_features':{},'optional_measurements':{},'registered_tools':{},'max_tools':2}
        with patch.dict(sys.modules,{'openai':SimpleNamespace(OpenAI=lambda **kwargs:client)}),patch.object(ctrl,'model_settings',return_value=('k','url','mock')),patch.object(ctrl,'encode_image',return_value='data:image/png;base64,FAKE'):
            REAL_CALL('plan',obs,{'image_path':'PRIVATE_PATH','caption':'caption','context':'context'},'gpt',profile)
            guided=client.chat.completions.create.call_args.kwargs['messages']
            self.assertIn('V7:',guided[0]['content'])
            self.assertNotIn('PRIVATE_PATH',str(guided))
            self.assertIn('caption',str(guided[1]))
            REAL_CALL('plan',obs,{'image_path':'PRIVATE_PATH'},'gpt',None)
            generic=client.chat.completions.create.call_args.kwargs['messages']
            self.assertNotIn('Human-annotated evidence taxonomy',generic[0]['content'])
            self.assertNotIn('paper_text',str(generic[1]))
            self.assertEqual(guided[1]['content'][1],generic[1]['content'][1])
    def test_parse_blind_rejects_invalid(self):
        with self.assertRaises(ValueError):ctrl.parse_blind('{"action":"finish","tool":null,"ai_score":0.5,"reason":"x"}',[])

if __name__=='__main__':unittest.main()
