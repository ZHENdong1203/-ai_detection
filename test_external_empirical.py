"""Offline regression coverage for the isolated external empirical path."""
import json,unittest
from pathlib import Path
from unittest.mock import patch
from detection import v7, v82_agent_experiment as runner, v82_fusion as fusion, sample_manager as sm
from detection import external_empirical as ext, human_evidence_knowledge as knowledge, annotation_workflow as aw
from detection import dataset_b_test as btest, baseline
import test_v82_agent as fixtures

class ExternalEmpiricalTests(unittest.TestCase):
    def test_external_calibration_and_legacy_resume(self):
        f=fixtures.V82Tests('test_gate');f.setUp();self.addCleanup(f.doCleanups)
        with patch.object(btest,'OUT',runner.OUT),patch.object(baseline,'model_settings',return_value=('k','url','mock-model')):
            a=f.samples();b=f.samples('B',100)
            # Complete annotations matching A; legacy target A must reject all.
            rows=[{**r,'split':'dev'} for r in a[:8]]
            p=knowledge.OUT/'dataset_a_split.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            for r in rows:
                task=aw.task_id(r['image_id'])
                for reviewer in ('A01','A02'):
                    aw.save('image_labels',{'record_id':task+reviewer,'task_id':task,'reviewer':reviewer,'status':'completed'})
                    aw.save('visual_evidence',{'record_id':task+reviewer+'V1','task_id':task,'reviewer':reviewer,'category':'V1','evidence_type':'anomaly'})
            runner.run_many(a,'gpt',('full',),'legacy_a')
            options=btest.model_options();parent=next(iter(options.values()))
            self.assertEqual(parent['profile']['mode'],'rubric_only')
            # Simulate a partially completed legacy B: after three failures,
            # checkpoints/config remain. Resume unchanged with the upgraded code.
            orig=f.detect.side_effect
            def interrupted(sample,provider,mode):
                if int(Path(sample['image_path']).stem.split('_')[1])>=103:raise RuntimeError('synthetic interruption')
                return orig(sample,provider,mode)
            f.detect.side_effect=interrupted
            try:
                interrupted_name,partial=btest.run_test(b,parent,'full')
                self.assertFalse(partial['full'][0])
            finally:f.detect.side_effect=orig
            cfg_before=(runner.OUT/runner.STAGE_DIR/interrupted_name/'run_config.json').read_bytes()
            old_name,old_res=btest.run_test(b,parent,'full')
            self.assertEqual(interrupted_name,old_name)
            self.assertEqual(len(old_res['full'][0]),len(b))
            self.assertEqual(cfg_before,(runner.OUT/runner.STAGE_DIR/old_name/'run_config.json').read_bytes())
            old_path=runner.OUT/runner.STAGE_DIR/old_name/'run_config.json'
            original=old_path.read_bytes(); frozen_parent=Path(parent['path']).read_bytes()
            before=(f.calls.call_count,f.detect.call_count)
            self.assertEqual(btest.run_test(b,parent,'full')[0],old_name)
            self.assertEqual(before,(f.calls.call_count,f.detect.call_count))
            # Build + fit on A, not B. No new baseline calls when parent exists.
            base_calls=f.detect.call_count
            name,path=ext.prepare_model(parent,b)
            self.assertTrue(path.is_file());self.assertEqual(f.detect.call_count,base_calls)
            model=v7.load_json(path)
            self.assertEqual(model['human_evidence_profile']['source_count'],8)
            self.assertEqual(model['human_evidence_profile']['focused_dimensions'],['V1'])
            self.assertFalse((runner.OUT/'runs'/name).exists())
            self.assertFalse((runner.OUT/'runs'/(name+'_baseline')).exists())
            self.assertNotIn('label',model['external_empirical']['target_sources'][0])
            self.assertEqual(old_path.read_bytes(),original);self.assertEqual(Path(parent['path']).read_bytes(),frozen_parent)
            counts=(f.calls.call_count,f.detect.call_count)
            self.assertEqual(ext.prepare_model(parent,b),(name,path));self.assertEqual(counts,(f.calls.call_count,f.detect.call_count))
            option=btest.model_options()[str(path)]
            with patch.object(v7,'fit_params',side_effect=AssertionError('B must not fit')),patch.object(fusion,'fit',side_effect=AssertionError('B must not fit')):
                new_name,new_res=btest.run_test(b,option,'full')
                self.assertTrue(new_name.startswith('b_v82emp_'));self.assertNotEqual(old_name,new_name)
                self.assertEqual(len(new_res['full'][0]),len(b))
                self.assertEqual(f.detect.call_count,base_calls)
                self.assertTrue(all(r['agent_trace']['human_evidence']['empirical_focus_enabled'] for r in new_res['full'][0]))
                before=(f.calls.call_count,f.detect.call_count)
                btest.run_test(b,option,'full');self.assertEqual(before,(f.calls.call_count,f.detect.call_count))
            self.assertEqual(old_path.read_bytes(),original)
            self.assertEqual(set(btest.result_groups()),{('V8.2',old_name),('V8.2',new_name)})
            groups=btest.result_groups();comp=btest.empirical_parent_comparison(groups[('V8.2',new_name)],groups)
            self.assertEqual(comp['common'],len(b));self.assertTrue(comp['same_direct_predictions'])
            flip=[{**r,'label':1-r['label']} for r in b]
            ext.validate_test(model,flip) # target commitment is label blind
            with self.assertRaises(ValueError):ext.validate_test(model,f.samples('B',200))
            with self.assertRaises(ValueError):ext.check_isolation(a,model['human_evidence_profile'],a)

if __name__=='__main__':unittest.main()
