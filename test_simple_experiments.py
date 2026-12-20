"""Offline regression for one frozen cohort, shared history and V8-only UI backend."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from detection import fixed_cohort as cohort, sample_manager as sm, simple_results as catalog, simple_execution as execution, v7
from detection import v8_agent_experiment as v8, v81_agent_experiment as v81
from detection.benchmark import write_jsonl

class SimpleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.enterContext(patch.object(sm,'SET_DIR',self.root/'sets'))
        self.enterContext(patch.object(catalog,'OUT',self.root))
        self.enterContext(patch.object(execution,'OUT',self.root))
        self.orig=cohort.archive()
        cohort.save_manifest(self.orig)
        self.samples=sm.samples_for(self.orig['sample_set_id'])
    def migrate(self,change):
        rows=[dict(x) for x in self.orig['samples']]
        change(rows)
        payload={**{k:v for k,v in self.orig.items() if k not in ('sample_set_id','samples')},'samples':rows}
        obj=cohort.save_manifest({**payload,'sample_set_id':'set_'+sm.digest(payload)})
        return sm.samples_for(obj['sample_set_id'])
    def save(self,name,samples,method='baseline',mode='image_only',ablation=None,n=160):
        c={'method':method,'model':'test','provider':'gpt','input_mode':mode,'prompt_hash':'test_hash','prompt_version':v8.AGENT_VERSION if method=='multi_agent' else 'direct','sample_set_id':samples[0]['sample_set_id'],'image_ids':sorted(s['image_id'] for s in samples)}
        if ablation:c.update(ablation=ablation,v8_stage_run_id='stage')
        folder=self.root/'runs'/name;folder.mkdir(parents=True)
        (folder/'config.json').write_text(json.dumps(c))
        write_jsonl(folder/'predictions.jsonl',[{**s,**{k:c[k] for k in v7.BASE_KEYS},'status':'ok','prediction':s['label'],'confidence':.8,**({'ablation':ablation} if ablation else {})} for s in samples[:n]])
    def test_original_exactly_160(self):
        self.assertEqual(len(self.samples),160)
        self.assertEqual(sum(s['label']==1 for s in self.samples),80)
    def test_text_migration_not_image_change(self):
        enriched=self.migrate(lambda rows:[r.update(caption='caption',context='context') for r in rows])
        self.assertTrue(cohort.equivalent(enriched))
        wrong=self.migrate(lambda rows:rows[0].update(image_sha256='a'*64))
        self.assertFalse(cohort.equivalent(wrong))
        self.assertEqual(cohort.resolve()[0]['sample_set_id'],enriched[0]['sample_set_id'])
    def test_catalog_filters_and_pair(self):
        enriched=self.migrate(lambda rows:[r.update(caption='caption',context='context') for r in rows])
        other=self.migrate(lambda rows:rows[0].update(image_sha256='a'*64))
        self.save('direct',self.samples)
        self.save('partial',self.samples,n=20)
        self.save('v8',enriched,'multi_agent',ablation='full')
        self.save('other',other)
        self.save('context',enriched,mode='context_aware')
        entries={e['name']:e for e in catalog.catalog()}
        self.assertEqual(set(entries),{'direct','partial','v8','context'})
        self.assertEqual(entries['partial']['full']['valid'],20)
        self.assertEqual({e['name'] for e in catalog.latest_methods(catalog.baselines(list(entries.values())))},{'direct','context'})
        self.assertEqual(catalog.paired(entries['v8'],entries['direct'])['common'],160)
        self.assertFalse(catalog.comparable(entries['v8'],entries['context']))
    def test_agent_exec_uses_model_runner_and_native_schema(self):
        with patch.object(execution,'latest_source',return_value=None),patch.object(v8,'run_many',return_value={'full':()}) as runner:
            execution.run_agent(self.samples,'gpt','image_only',('full',),'new',True)
            self.assertEqual(runner.call_args.kwargs['schema'],v7.NATIVE)
            self.assertEqual(runner.call_args.args[2],('full',))
    def test_v81_new_default_backend(self):
        with patch.object(execution,'latest_source',return_value=None),patch.object(v81,'run_many',return_value={'full':()}) as run:
            execution.run_agent_v81(self.samples,'gpt','image_only',('full',),'new81',True)
            self.assertEqual(run.call_args.args[2],('full',))
            self.assertEqual(run.call_args.kwargs['schema'],v7.NATIVE)
    def test_v81_and_v8_catalog_coexist(self):
        self.save('new81',self.samples,'multi_agent',ablation='full')
        folder=self.root/'runs'/'new81'
        c=json.loads((folder/'config.json').read_text());c.update(prompt_version=v81.AGENT_VERSION,v81_stage_run_id='stage')
        (folder/'config.json').write_text(json.dumps(c))
        rows=[json.loads(x) for x in (folder/'predictions.jsonl').read_text().splitlines()]
        for r in rows:r['prompt_version']=v81.AGENT_VERSION
        write_jsonl(folder/'predictions.jsonl',rows)
        self.save('old8',self.samples,'multi_agent',ablation='full')
        entries={e['name']:e for e in catalog.catalog()}
        self.assertIn('V8.1',catalog.title(entries['new81']['config']))
        self.assertEqual(catalog.title(entries['old8']['config']),'V8 Full Agent')
    def test_completed_uses_offline_recovery(self):
        stage=self.root/'v8_agent_runs'/'done';stage.mkdir(parents=True)
        (stage/'run_config.json').write_text(json.dumps({'baseline':{'provider':'gpt','input_mode':'image_only','sample_set_id':self.samples[0]['sample_set_id']},'variants':['v7','full'],'runner':v8.RUNNER_VERSION}))
        (stage/'status.json').write_text(json.dumps({'evidence_complete':160}))
        with patch.object(v8,'publish_saved_run',return_value={}) as pub,patch.object(v8,'run_many') as paid:
            execution.run_agent(self.samples,'gpt','image_only',('full',),'done',True)
            pub.assert_called_once();paid.assert_not_called()

if __name__=='__main__': unittest.main()
