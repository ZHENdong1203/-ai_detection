import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image

from detection import v7, sample_manager as sm
from detection.v7_tools import normalized_image, additional_features
from detection.baseline import PROMPT_VERSION, PROMPT_HASH

def cfg(sid,ids):
    return {'method':'baseline','sample_set_id':sid,'image_ids':ids,
            'provider':'gpt','model':'gpt-4.1','input_mode':'image_only',
            'prompt_version':PROMPT_VERSION,'prompt_hash':PROMPT_HASH}

def raw(label):
    return {'version':'flat_fill_v2','eligible_fill_ratio':.3,'candidate_pixel_ratio':.00001*label,
            'candidates_per_megapixel_fill':float(label),'flat_fill_residual_mean':.2+label,
            'flat_fill_residual_p95':.4+label,'width':9999,'height':9999,
            'candidate_count':10000,'eligible_fill_pixels':9999,'analysis_radius':5}

def synthetic(dataset='A',offset=0,verified=True):
    rows=[]
    for i in range(20):
        for label in (0,1):
            id=f'{dataset}_{i}_{label}'
            b=dict(image_id=id, label=label,dataset=dataset,paper_id=f'paper_{offset+i}',
                   candidate_id=f'c_{offset+i}',image_sha256=v7.digest(id),sample_set_id='set_'+dataset,
                   generator='gen' if label else None,mode='text' if label else None,
                   label_basis='synthetic_test',status='ok',prediction=0,confidence=.6)
            rows.append(v7.create_item(b,raw(label),v7.NATIVE))
    return v7.make_bundle(cfg('set_'+dataset,[r['image_id'] for r in rows]),rows,v7.NATIVE,'live_collection' if verified else 'historical_replay',verified)

class V7Tests(unittest.TestCase):
    def test_oof_determinism_full_coverage(self):
        bundle=synthetic()
        a,p=v7.oof(bundle);b,q=v7.oof(bundle)
        self.assertEqual(a,b);self.assertEqual(p,q)
        self.assertEqual(len(p['v7_fusion']),40)
        self.assertEqual(a['metrics']['v7_fusion']['coverage'],1)
        self.assertEqual(a['metrics']['v7_fusion']['accuracy'],1)
        self.assertEqual(a['metrics']['baseline']['accuracy'],.5)
        self.assertTrue(all(f['group_overlap']==0 for f in a['fold_audit']))
        by_paper={}
        for r in p['v7_fusion']:by_paper.setdefault(r['paper_id'],set()).add(r['fold'])
        self.assertTrue(all(len(x)==1 for x in by_paper.values()))
        self.assertFalse(a['independent_claim_allowed'])

    def test_feature_whitelist_and_null(self):
        r=raw(1);r['paper_id']='leak';r['label']=1;r['candidate_pixel_ratio']=None
        f=v7.tool_features(r,v7.NATIVE)
        self.assertEqual(set(f),set(v7.CV_KEYS));self.assertIsNone(f['candidate_pixel_ratio'])
        r['candidate_pixel_ratio']=1.2
        with self.assertRaises(ValueError):v7.tool_features(r,v7.NATIVE)

    def test_duplicate_group_links(self):
        r=synthetic()['rows'][:3]
        r[1]['paper_id']='another';r[1]['candidate_id']=r[0]['candidate_id']
        r[2]['paper_id']='third';r[2]['image_sha256']=r[1]['image_sha256']
        self.assertEqual(len(set(v7.group_ids(r))),1)

    def test_frozen_inference_and_reject_leakage(self):
        train=synthetic();model=v7.fit_frozen(train)
        rep,p=v7.test_frozen(synthetic('B',100),model)
        self.assertEqual(rep['metrics']['v7_fusion']['accuracy'],1)
        self.assertEqual(rep['source_overlap']['paper_id'],0)
        with self.assertRaisesRegex(ValueError,'paper_id'):v7.test_frozen(synthetic('B',0),model)
        with self.assertRaises(ValueError):v7.oof(synthetic('B',100))
        with self.assertRaises(ValueError):v7.fit_frozen(synthetic('B',100))
        with self.assertRaisesRegex(ValueError,'SHA256'):v7.test_frozen(synthetic('B',100),v7.fit_frozen(synthetic(verified=False)))
        model['models']['v7_fusion']['parameters']['intercept']=999
        with self.assertRaisesRegex(ValueError,'完整性'):v7.test_frozen(synthetic('B',100),model)

    def test_feature_bundle_tamper(self):
        b=synthetic();b['rows'][0]['label']=1-b['rows'][0]['label']
        with self.assertRaisesRegex(ValueError,'校验'):v7.oof(b)
        b.pop('bundle_sha256')
        with self.assertRaises(ValueError):v7.oof(b)

    def test_replay_join_and_manifest_validation(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(sm,'SET_DIR',Path(tmp)/'sets'):
            root=Path(tmp)
            samples=[]
            for i in range(8):
                for label in (0,1):
                    path=root/f'{i}_{label}.png'
                    Image.new('RGB',(16,16),(i*10,label*120,0)).save(path)
                    samples.append(dict(image_id=f'{i}_{label}',label=label,dataset='A',
                                        paper_id=f'p{i}',candidate_id=f'c{i}',image_path=str(path),
                                        label_basis='synthetic_test',generator='g' if label else None,mode='m' if label else None))
            sid=sm.freeze(samples,'full',source='A')['sample_set_id']
            samples=sm.samples_for(sid)
            bc=cfg(sid,[s['image_id'] for s in samples])
            ac={**bc,'method':'multi_agent','prompt_version':'five_role_v6','prompt_hash':'fake_v6_prompt'}
            br=[{**s,**{k:bc[k] for k in v7.BASE_KEYS},'status':'ok','prediction':0,'confidence':.6} for s in samples]
            ar=[{**s,**{k:ac[k] for k in v7.BASE_KEYS},'status':'ok','prediction':None,'ai_score':.5,
                 'agent_trace':{'visual_preprocess':raw(s['label'])}} for s in samples]
            def save(folder,c,rows):
                folder.mkdir(exist_ok=True);v7.write_json(folder/'config.json',c)
                (folder/'predictions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
            b,a=root/'baseline',root/'agent';save(b,bc,br);save(a,ac,[*ar,ar[0]])
            bundle=v7.replay(b,a,True)
            self.assertEqual(bundle['hash_verification'],'actual_frozen_image_bytes')
            self.assertEqual(bundle['duplicates']['v6'],1)
            with patch('detection.v7_tools.extract',side_effect=lambda path,schema:raw(int(Path(path).stem[-1]))) as extract:
                collected=v7.collect(b,cache_dir=root/'cache')
                self.assertEqual(extract.call_count,16)
                self.assertEqual(collected,v7.collect(b,cache_dir=root/'cache'))
                self.assertEqual(extract.call_count,16)
            ar[0]['paper_id']='wrong';save(a,ac,ar)
            with self.assertRaises(ValueError):v7.replay(b,a)
            save(a,ac,ar[1:])
            with self.assertRaisesRegex(ValueError,'ID'):v7.replay(b,a)
            Path(samples[0]['image_path']).write_bytes(b'tampered')
            with self.assertRaises(ValueError):v7.collect(b)

    def test_actual_normalized_pixel_tools(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'input.png';Image.new('RGB',(32,80),'white').save(p)
            im=normalized_image(p);self.assertEqual(im.size,(768,768))
            values=additional_features(im);self.assertEqual(values['edge_density'],0)
            self.assertEqual(values['local_edge_p90'],0);self.assertIsNone(values['high_frequency_ratio'])

    def test_single_image_only_mocked_api(self):
        model=v7.fit_frozen(synthetic())
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'image.png';Image.new('RGB',(24,24),'red').save(p)
            with patch('detection.baseline.detect',return_value={'prediction':0,'confidence':.6,'reasoning':'test'}) as detect,patch('detection.baseline.model_settings',return_value=('key','url','gpt-4.1')),patch('detection.v7_tools.extract',return_value=raw(1)):
                result=v7.predict_image(p,model)
                self.assertEqual(detect.call_args.args[0],{'image_path':str(p)})
                self.assertEqual(detect.call_count,1)
                self.assertEqual(result['prediction'],1)
                self.assertEqual(len(result['evidence_contributions']),6)

    def test_context_prediction_accepts_only_explicit_matching_inputs(self):
        b=synthetic()
        b['baseline']['input_mode']='context_aware'
        for r in b['rows']:
            r['context_input_sha256']=v7.context_input_sha256({'caption':'train','context':'method'})
        b['bundle_sha256']=v7.digest({k:x for k,x in b.items() if k!='bundle_sha256'})
        model=v7.fit_frozen(b)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.png';Image.new('RGB',(24,24),'blue').save(p)
            with patch('detection.baseline.detect',return_value={'prediction':0,'confidence':.6}) as detect,patch('detection.baseline.model_settings',return_value=('key','url','gpt-4.1')),patch('detection.v7_tools.extract',return_value=raw(1)):
                with self.assertRaises(ValueError):v7.predict_image(p,model)
                with self.assertRaises(ValueError):v7.predict_image(p,v7.fit_frozen(synthetic()),caption='not allowed')
                result=v7.predict_image(p,model,caption='Figure 1',context='Method section')
                self.assertEqual(detect.call_count,1)
                self.assertEqual(detect.call_args.args,({'image_path':str(p),'caption':'Figure 1','context':'Method section'},'gpt','context_aware'))
                self.assertEqual(result['input_mode'],'context_aware')
                self.assertEqual(result['prediction'],1)

    def test_context_historical_replay_checks_text_and_bundle_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=synthetic()['rows']
            bc={**cfg('set_A',[r['image_id'] for r in source]),'input_mode':'context_aware'}
            ac={**bc,'method':'multi_agent','prompt_version':'five_role_v6','prompt_hash':'mock_v6'}
            br=[{**r,**{k:bc[k] for k in v7.BASE_KEYS},'prediction':0,'confidence':.6,'status':'ok','caption':'Figure','context':'Method'} for r in source]
            ar=[{**r,**{k:ac[k] for k in v7.BASE_KEYS},'prediction':0,'confidence':.6,'status':'ok','caption':'Figure','context':'Method','agent_trace':{'visual_preprocess':raw(r['label'])}} for r in source]
            def save(folder,c,rows):
                folder.mkdir(exist_ok=True);v7.write_json(folder/'config.json',c)
                (folder/'predictions.jsonl').write_text(''.join(v7.stable_json(r)+'\n' for r in rows),encoding='utf-8')
            b,a=root/'b',root/'a';save(b,bc,br);save(a,ac,ar)
            bundle=v7.replay(b,a)
            self.assertEqual(bundle['baseline']['input_mode'],'context_aware')
            self.assertTrue(all(r['context_input_sha256']==v7.context_input_sha256(br[0]) for r in bundle['rows']))
            self.assertEqual(v7.oof(bundle)[0]['metrics']['v7_fusion']['accuracy'],1.)
            ar[0]['context']='Wrong text';save(a,ac,ar)
            with self.assertRaises(ValueError):v7.replay(b,a)
            bundle['rows'][0].pop('context_input_sha256')
            bundle['bundle_sha256']=v7.digest({k:x for k,x in bundle.items() if k!='bundle_sha256'})
            with self.assertRaisesRegex(ValueError,'文本哈希'):v7.validate_bundle(bundle)

    def test_report_exports_and_immutable(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);b=synthetic();v7.run_development(b,out)
            for n in ('bundle.json','report.json','frozen_model.json','metrics.csv','paired_predictions.csv'):
                self.assertTrue((out/n).is_file())
            v7.run_development(b,out)
            with self.assertRaises(ValueError):v7.run_development(synthetic(offset=200),out)

if __name__=='__main__':unittest.main()
