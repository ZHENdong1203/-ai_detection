import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from PIL import Image
import sample_text as st
from detection import frozen_text as ft, sample_manager as sm, benchmark
import pipeline

def put_rows(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')

class FrozenTextTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.enterContext(patch.object(sm,'SET_DIR',self.root/'data'/'detection'/'sample_sets'))
        self.c=dict(candidate_id='paper_f8_p1',paper_id='paper',figure_no=8,page=1,year=2023,
                    caption='Figure 8: Architecture.',method_context='',figure_context='',image_path='data/candidates/original.png',
                    source_label='high_confidence_human')
        self.rows=[]
        for label,name in ((0,'candidates/original.png'),(1,'generated/new.png')):
            path=self.root/'data'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(name.encode())
            self.rows.append(dict(image_id=f'id{label}',candidate_id=self.c['candidate_id'],paper_id='paper',figure_no=8,
                label=label,dataset='A',year=2023,caption=self.c['caption'],context='',image_path=str(path)))
        self.obj=sm.freeze(self.rows,'balanced_stratified',1,1,42,'A')
        put_rows(self.root/'data/candidates.jsonl',[self.c])
    def make_pdf(self):
        path=self.root/'data/pdfs/2023/paper.pdf';path.parent.mkdir(parents=True,exist_ok=True)
        doc=fitz.open();page=doc.new_page()
        # Deliberately no explicit Figure 8 reference nor method section: test genuine page-body fallback.
        text='The network applies a convolution operation before the nonlinear activation. The resulting tensor is rearranged into spatial channels with a space to depth transformation for the following layer.'
        page.insert_textbox(fitz.Rect(55,150,550,350),text,fontsize=11)
        doc.save(path);doc.close()
    def test_archive_digest_and_text_coverage(self):
        obj=ft.read_frozen(ft.ARCHIVE);r=obj['samples']
        self.assertEqual(len(r),160)
        self.assertEqual(sum(x['label']==1 for x in r),80)
        self.assertEqual(sum(st.present(x['caption']) for x in r),160)
        self.assertEqual(sum(st.present(x['context']) for x in r),156)
        self.assertEqual(len({x['candidate_id'] for x in r if not st.present(x['context'])}),2)
    def test_missing_pdf_never_activates_then_pdf_backfills(self):
        old=self.obj['sample_set_id']
        before=sm.SET_DIR/(old+'.json')
        old_bytes=before.read_bytes()
        a=ft.enrich(self.obj,self.root,True)
        self.assertIsNone(a['new_sample_set_id']);self.assertEqual(a['context_complete'],0);self.assertIsNone(sm.active_id())
        self.make_pdf()
        a=ft.enrich(self.obj,self.root,True)
        self.assertEqual(a['context_complete'],2);self.assertEqual(a['verified_images'],2)
        sid=a['new_sample_set_id'];self.assertNotEqual(sid,old);self.assertEqual(sm.active_id(),sid)
        new=sm.load(sid,verify=True)
        self.assertEqual(new['strategy'],self.obj['strategy']);self.assertEqual(new['seed'],42)
        self.assertEqual({s['image_sha256'] for s in new['samples']},{s['image_sha256'] for s in self.obj['samples']})
        self.assertEqual(new['samples'][0]['context'],new['samples'][1]['context'])
        self.assertIn('The network applies',new['samples'][0]['context'])
        self.assertEqual(before.read_bytes(),old_bytes)
        self.assertTrue(all(r['context_source']=='pdf_figure_page_body' for r in a['changes']))
        self.assertEqual(ft.enrich(new,self.root,True)['new_sample_set_id'],sid)
    def test_image_change_rejected(self):
        self.make_pdf()
        Path(self.obj['samples'][0]['image_path']).write_bytes(b'wrong image')
        a=ft.enrich(self.obj,self.root,True)
        self.assertEqual(a['verified_images'],1)
        self.assertIsNone(a['new_sample_set_id'])
    def test_relocated_windows_image_validated(self):
        row={**self.obj['samples'][0],'image_path':r'D:\old\data\candidates\original.png'}
        self.assertEqual(ft.local_image(row,self.root),str(self.root/'data/candidates/original.png'))
    def test_backfill_generation_and_benchmark(self):
        self.make_pdf()
        g=dict(candidate_id=self.c['candidate_id'],provider='gpt',model='m',mode='text_basic',
               generated_path='data/generated/new.png',status='ok',prompt='do not copy me as context')
        err={**g,'status':'error','error':'failure'}
        path=self.root/'data/generations.jsonl'
        put_rows(path,[g,err])
        old=path.read_bytes()
        result=st.backfill_generations(self.root)
        self.assertEqual(result['updated'],1);self.assertEqual(result['complete'],1)
        self.assertEqual(result['sidecars_written'],1)
        self.assertTrue((self.root/'data/generated/new.metadata.json').is_file())
        self.assertEqual(Path(result['backup']).read_bytes(),old)
        a,b=st.read_rows(path)
        self.assertEqual(b,err);self.assertEqual(a['caption'],self.c['caption'])
        self.assertIn('The network applies',a['context'])
        self.assertNotIn(g['prompt'],a['context'])
        self.assertEqual(st.backfill_generations(self.root)['updated'],0)
        put_rows(self.root/'data/reviews.jsonl',[{'candidate_id':self.c['candidate_id'],'approved':True}])
        with patch.object(benchmark,'DATA',self.root/'data'),patch.object(benchmark,'ROOT',self.root),patch.object(benchmark,'OUT',self.root/'data/detection'):
            rows,_=benchmark.build_a()
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['caption'],rows[1]['caption'])
        self.assertEqual(rows[0]['context'],rows[1]['context'])
    def test_new_generation_saves_text_for_each_image(self):
        self.make_pdf()
        put_rows(self.root/'data/reviews.jsonl',[{'candidate_id':self.c['candidate_id'],'approved':True}])
        buffer=io.BytesIO();Image.new('RGB',(8,8)).save(buffer,format='PNG')
        data=self.root/'data'
        with patch.multiple(pipeline,ROOT=self.root,DATA=data,CANDIDATES=data/'candidates.jsonl',
                             MANIFEST=data/'papers.jsonl',REVIEWS=data/'reviews.jsonl',GENERATIONS=data/'generations.jsonl'),\
                patch('generation_engine.make_prompt',return_value='generated prompt') as prompt,\
                patch('generation_engine.render',return_value=(buffer.getvalue(),'mock')):
            pipeline.generate(1,'gpt',0,mode='text_basic')
        row=st.read_rows(data/'generations.jsonl')[0]
        self.assertEqual(row['caption'],self.c['caption'])
        self.assertEqual(row['text_status'],'complete')
        self.assertEqual(row['context'],prompt.call_args.args[0]['method_context'])
        self.assertTrue((self.root/row['generated_path']).is_file())
        self.assertEqual(json.loads((self.root/row['generated_path']).with_suffix('.metadata.json').read_text()),row)

if __name__=='__main__':unittest.main()
