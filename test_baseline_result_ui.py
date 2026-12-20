"""Offline parity regression: identical data and widgets for both result pages.

A lightweight Streamlit recorder tests the view calls, not browser pixels.
No live model or model billing is involved.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
from PIL import Image
from detection import baseline_result_ui as view, sample_manager as sm
from detection.experiment import evaluate
from detection.benchmark import write_jsonl

class Recorder(ModuleType):
    def __init__(self):
        super().__init__('streamlit')
        self.events=[]
        self.session_state={}
        self.show_history=False
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def columns(self,n):
        return [self]*(n if isinstance(n,int) else len(n))
    def expander(self,label,**kwargs):
        self.events.append(('expander',label));return self
    def selectbox(self,label,options,**kwargs):
        key=kwargs.get('key')
        value=self.session_state.get(key,options[0])
        self.events.append(('selectbox',label,list(options)))
        return value
    def checkbox(self,label,**kwargs):
        self.events.append(('checkbox',label))
        return self.show_history
    def __getattr__(self,kind):
        # A module loader may probe dunder fields.
        if kind.startswith('__'):raise AttributeError(kind)
        def record(*args,**kwargs):
            self.events.append((kind,*args))
        return record

class BaselineResultTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.enterContext(patch.object(sm,'SET_DIR',self.root/'sets'))
        rows=[]
        for i in range(4):
            p=self.root/f'i{i}.png';Image.new('RGB',(8,8),(i*40,20,20)).save(p)
            rows.append({'image_id':f'i{i}','dataset':'A','label':i%2,'label_basis':'mock',
                         'candidate_id':f'c{i}','paper_id':f'p{i}','image_path':str(p),
                         'generator':'gpt' if i%2 else None,'mode':'text' if i%2 else None,
                         'caption':'same caption','context':'same context'})
        self.sid=sm.freeze(rows,'full',source='A')['sample_set_id']
        self.samples=sm.samples_for(self.sid)
        self.rows=[{**r,'status':'ok','prediction':int(i in (1,2)),
                    'confidence':.75,'reasoning':'test'} for i,r in enumerate(self.samples)]
        self.st=Recorder()
        self.enterContext(patch.dict(sys.modules,{'streamlit':self.st}))
    def save(self,name,rows,enhanced=False,mode='image_only'):
        folder=self.root/'runs'/name;folder.mkdir(parents=True)
        conf={'sample_set_id':self.sid,'image_ids':[r['image_id'] for r in self.samples],
              'method':'enhanced_baseline' if enhanced else 'baseline','model':'mock',
              'provider':'gpt','input_mode':mode}
        if enhanced:conf['baseline_variant']='sc3'
        (folder/'config.json').write_text(json.dumps(conf),encoding='utf-8')
        write_jsonl(folder/'predictions.jsonl',rows)
        (folder/'errors.csv').write_text('image_id,label,prediction\n',encoding='utf-8')
        return folder
    def test_identical_widgets_and_values(self):
        direct=self.save('direct',self.rows)
        enhanced=self.save('sc3',self.rows,True)
        a=view.render_result_detail(direct,'direct')
        first=list(self.st.events);self.st.events.clear()
        b=view.render_result_detail(enhanced,'enhancement')
        self.assertEqual(first,self.st.events)
        self.assertEqual(a['metrics'],b['metrics'])
        self.assertEqual(a['metrics']['overall'],evaluate(self.rows)['overall'])
        self.assertEqual([x[1] for x in first if x[0]=='metric'],[title for _,title in view.METRIC_ITEMS])
        self.assertTrue(any(x[0]=='dataframe' and x[1]==[
            {'真实':'Human','预测 Human':1,'预测 AI':1},
            {'真实':'AI','预测 Human':1,'预测 AI':1}] for x in first))
        self.assertEqual([x[3] for x in first if x[0]=='download_button'],
                         ['metrics.json','predictions.jsonl','errors.csv'])
    def test_partial_result_and_read_only(self):
        partial=[*self.rows[:2],{**self.rows[2],'status':'error','prediction':None,'error':'test failure'}]
        folder=self.save('partial',partial,True)
        before={p.name:p.read_bytes() for p in folder.iterdir()}
        self.st.events.clear()
        d=view.render_result_detail(folder,'partial')
        self.assertEqual(d['metrics']['overall']['n'],2)
        self.assertEqual(d['metrics']['full_sample']['n'],4)
        self.assertEqual(d['metrics']['full_sample']['coverage'],.5)
        self.assertEqual(len(d['incomplete']),1)
        self.assertTrue(any(x[0]=='warning' and '覆盖率不足' in x[1] for x in self.st.events))
        self.assertTrue(any(x[0]=='download_button' and x[3]=='predictions_all.jsonl' for x in self.st.events))
        self.assertEqual(before,{p.name:p.read_bytes() for p in folder.iterdir()})
    def test_history_missing_image(self):
        folder=self.save('history',self.rows,True)
        for r in self.samples:Path(r['image_path']).unlink()
        detail=view.render_result_detail(folder,'history')
        self.assertEqual(detail['metrics']['full_sample']['n'],4)
        self.assertTrue(any(x[0]=='warning' and '图片文件不存在' in x[1] for x in self.st.events))
    def test_empty_and_legacy(self):
        folder=self.save('empty',[],True)
        detail=view.render_result_detail(folder,'empty')
        self.assertEqual(detail['metrics']['full_sample']['valid'],0)
        self.assertIsNone(detail['metrics']['overall']['accuracy'])
        self.assertEqual([x[2] for x in self.st.events if x[0]=='metric'],['N/A']*8)
        (folder/'config.json').unlink()
        self.assertIsNotNone(view.load_result_detail(folder)['manifest_error'])
    def test_enhancement_history_view_and_mode_filter(self):
        from detection import enhanced_baseline_ui as ui
        self.save('direct',self.rows)
        first=self.save('sc3_image',self.rows,True)
        other=self.save('sc3_context',self.rows,True,'context_aware')
        with patch.object(ui,'OUT',self.root),patch.object(ui,'st',self.st):
            catalog=ui.saved_runs()
            self.assertEqual(set(catalog),{'direct','sc3_image','sc3_context'})
            with patch.object(ui,'render_result_detail',return_value=None) as render:
                ui.render_saved_results(catalog,self.samples,'image_only')
                self.assertEqual(render.call_args.args[0],first)
                self.st.show_history=True
                self.st.session_state['eb_result_selected_'+self.sid+'_image_only']='sc3_context'
                ui.render_saved_results(catalog,self.samples,'image_only')
                self.assertEqual(render.call_args.args[0],other)
                self.st.session_state.clear()
                ui.render_saved_results(catalog)
                self.assertIn(render.call_args.args[0],(first,other))
                self.assertNotEqual(render.call_args.args[0],self.root/'runs'/'direct')

if __name__=='__main__':unittest.main()
