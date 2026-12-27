"""Streamlit call-recorder regression of the configurable Agent frontend."""
import sys, importlib, unittest
from unittest.mock import patch, Mock
from pathlib import Path
from test_baseline_result_ui import Recorder
from detection import simple_execution as execution

class AgentUIRecorder(Recorder):
    def checkbox(self,label,**kwargs):
        self.events.append(('checkbox',label))
        return self.session_state.get(kwargs.get('key'),kwargs.get('value',False))
    def button(self,label,**kwargs):
        self.events.append(('button',label))
        return kwargs.get('key') in ('simple_agent_start','simple_ablation_start')
    def selectbox(self,label,options,**kwargs):
        opts=list(options)
        self.events.append(('selectbox',label,opts))
        return self.session_state.get(kwargs.get('key'),opts[kwargs.get('index',0)])

class ConfigurableUITests(unittest.TestCase):
    def setUp(self):
        fake=AgentUIRecorder()
        self.fake=fake
        with patch.dict(sys.modules,{'streamlit':fake}):
            ui=importlib.import_module('detection.simple_experiment_ui')
        self.ui=ui
        self.enterContext(patch.object(ui,'st',fake))
        fake.session_state['simple_v8_recover_checked']=True
        self.samples=[{'sample_set_id':'mock'}]*160
        self.enterContext(patch.object(ui,'get_samples',return_value=self.samples))
        self.cfg=self.enterContext(patch.object(ui,'config',return_value=('gpt','image_only',True,'test',True)))
        self.enterContext(patch.object(ui,'progress_ui',return_value=(None,None)))
        self.enterContext(patch.object(ui.results,'catalog',return_value=[]))
        self.enterContext(patch.object(ui,'pick',return_value=None))
        self.run=self.enterContext(patch.object(execution,'run_configured_agent',side_effect=self.mock_run))
    def mock_run(self,samples,provider,mode,spec,name,reuse,progress,notify):
        return {spec.preferred_variant:([{}]*160,{},Path(name if spec.preferred_variant=='full' else name+'_'+spec.preferred_variant))}
    def test_v82_off_runs_and_selects_off_result(self):
        self.fake.session_state['simple_agent_version']='v82'
        self.fake.session_state['simple_agent_human_enabled']=False
        self.ui.agent()
        spec=self.run.call_args.args[3]
        self.assertEqual(spec.variants,('no_human_evidence',))
        self.assertEqual(self.cfg.call_args.args[2],'v82off')
        self.assertEqual(self.fake.session_state['simple_agent_preferred'],'test_no_human_evidence')
    def test_v81_no_evidence_toggle_and_original_id(self):
        self.fake.session_state['simple_agent_version']='v81'
        self.ui.agent()
        self.assertEqual(self.run.call_args.args[3].version,'v81')
        self.assertEqual(self.cfg.call_args.args[2],'v81')
        self.assertFalse(any(ev[0]=='checkbox' and '启用人工证据' in ev[1] for ev in self.fake.events))
    def test_ablation_pair_is_default_and_uses_both_variants(self):
        self.ui.agent(ablation=True)
        spec=self.run.call_args.args[3]
        self.assertEqual(set(spec.variants),{'no_human_evidence','full'})
        self.assertEqual(self.cfg.call_args.args[2],'v82ev')
        self.assertEqual(self.fake.session_state['simple_ablation_preferred'],'test')
    def test_ablation_v81_original_variants(self):
        self.fake.session_state['simple_ablation_version']='v81'
        self.ui.agent(ablation=True)
        self.assertEqual(self.run.call_args.args[3].variants,tuple(execution.v81.ABLATIONS))
        self.assertEqual(self.cfg.call_args.args[2],'v81abl')

if __name__=='__main__':unittest.main()
