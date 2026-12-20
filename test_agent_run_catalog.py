"""Agent result discovery tests; no Streamlit, API calls, or file mutations."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from detection.agent_run_catalog import discover_runs,agent_version,run_title,v8_saved_status,V7,V8
from detection.benchmark import write_jsonl

class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)
        self.root=self.out/'runs'
        self.name='v8_gpt_i_d24e41148856'
        self.conf={'method':'multi_agent','prompt_version':V8,'v8_stage_run_id':self.name,'ablation':'full',
                   'provider':'gpt','input_mode':'image_only','image_ids':['i0','i1']}
    def save(self,name,conf,rows,mtime=100):
        folder=self.root/name;folder.mkdir(parents=True)
        if conf is not None:
            (folder/'config.json').write_text(json.dumps(conf),encoding='utf-8')
        path=folder/'predictions.jsonl';write_jsonl(path,rows)
        os.utime(path,(mtime,mtime))
        return folder
    def test_short_v8_id_discovered_from_config_and_sorted_by_time(self):
        self.save('agent_legacy',{'method':'multi_agent','prompt_version':'five_role_v6'},
                  [{'status':'ok','image_id':'i0','agent_trace':{}}],100)
        folder=self.save(self.name,self.conf,[{'status':'ok','image_id':'i0','prediction':1}],300)
        result=discover_runs(self.root)
        self.assertEqual(list(result),[self.name,'agent_legacy'])
        self.assertEqual(result[self.name]['folder'],folder)
        self.assertEqual(result[self.name]['version'],'V8')
        self.assertIn(self.name,run_title(self.name,result[self.name]))
        self.assertIn('Full Agent',run_title(self.name,result[self.name]))
    def test_baseline_and_v7_control_classification(self):
        baseline={**self.conf,'method':'baseline'}
        self.save(self.name+'_baseline',baseline,[{'status':'ok','image_id':'i0','agent_trace':{}}])
        self.save(self.name+'_v7',{**self.conf,'ablation':'v7'},[])
        self.save('v7_gpt_i_short',{'method':'multi_agent','prompt_version':V7},[])
        self.save('enhanced_sc3',{'method':'enhanced_baseline'},[{'status':'ok','baseline_trace':{}}])
        result=discover_runs(self.root)
        self.assertIsNone(result[self.name+'_baseline']['version'])
        self.assertIsNone(result['enhanced_sc3']['version'])
        self.assertEqual(result[self.name+'_v7']['version'],'V8')
        self.assertIn('V7 对照',run_title(self.name+'_v7',result[self.name+'_v7']))
        self.assertEqual(result['v7_gpt_i_short']['version'],'V7')
    def test_legacy_trace_after_first_three_and_missing_config(self):
        rows=[{'image_id':f'i{i}','status':'ok'} for i in range(5)]
        rows[-1]['agent_trace']={'decision':{}}
        self.save('old_unconfigured',None,rows)
        self.assertEqual(discover_runs(self.root)['old_unconfigured']['version'],'历史架构')
        self.assertIsNone(agent_version({'method':'baseline'},rows))
    def test_checkpoint_only_not_published(self):
        stage=self.out/'v8_agent_runs'/self.name;stage.mkdir(parents=True)
        (stage/'run_config.json').write_text(json.dumps({'baseline':{'image_ids':['i0','i1']},'variants':['v7','full']}))
        (stage/'status.json').write_text(json.dumps({'evidence_complete':2,'pending':0,'failures':[]}))
        (stage/'report.json').write_text('{}')
        self.save(self.name+'_baseline',{**self.conf,'method':'baseline'},[{'status':'ok'}])
        status=v8_saved_status(self.out,self.name)
        self.assertEqual(status['evidence_complete'],2)
        self.assertEqual(status['expected'],2)
        self.assertEqual(status['saved'],[])
        self.assertEqual(set(status['missing']),{self.name,self.name+'_v7'})
        self.assertTrue(status['report_exists'])
        self.assertNotIn(self.name,discover_runs(self.root))
        self.save(self.name,self.conf,[{'status':'ok','image_id':'i0'}])
        status=v8_saved_status(self.out,self.name)
        self.assertEqual(status['saved'],[self.name])
        self.assertEqual(status['missing'],[self.name+'_v7'])
    def test_missing_and_invalid_ids_and_no_mutation(self):
        self.assertIsNone(v8_saved_status(self.out,'../other'))
        self.assertIsNone(v8_saved_status(self.out,self.name))
        folder=self.save('v8_result',self.conf,[{'status':'error','image_id':'i0'}])
        before={x.name:x.read_bytes() for x in folder.iterdir()}
        self.assertEqual(discover_runs(self.root)['v8_result']['version'],'V8')
        self.assertEqual(before,{x.name:x.read_bytes() for x in folder.iterdir()})

if __name__=='__main__': unittest.main()
