import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image
import evaluation as ev


class EvaluationTests(unittest.TestCase):
    def test_metrics_errors_and_class_balance(self):
        samples=[dict(sample_id=str(i),label=label) for i,label in enumerate(['human','human','ai','ai'])]
        predictions={'0':dict(status='ok',label='human'),'1':dict(status='ok',label='ai'),
                     '2':dict(status='ok',label='ai'),'3':dict(status='error')}
        result=ev.metrics(samples,predictions)
        self.assertAlmostEqual(result['accuracy'],2/3)
        self.assertEqual(result['balanced_accuracy'],.75)
        self.assertEqual(result['coverage'],.75)
        self.assertEqual(result['matrix']['human']['ai'],1)
        self.assertEqual(result['errors'],1)

    def test_invalid_predictions(self):
        for raw in ['not json','{"label":"unknown"}','{"label":"ai","confidence":2,"reason":"x"}']:
            with self.assertRaises((ValueError,TypeError)):ev.parse_prediction(raw)

    def test_request_is_blind_and_resume_does_not_repeat_calls(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root=Path(tmp);image=root/'human_secret_filename.png'
            Image.new('RGB',(20,20),'white').save(image)
            sample=dict(sample_id='truth-human',label='human',image_path=image.name,paper_id='paper',year=2021,venue='ICLR')
            with patch.object(ev.core,'ROOT',root),patch.object(ev.core,'DATA',root/'data'),patch.object(ev,'dataset',return_value=[sample]):
                folder=ev.create_run('qwen-test','https://example.com/v1')
                response=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"label":"human","confidence":0.7,"reason":"visible lines"}'))],model='qwen-test',usage=None)
                with patch('openai.OpenAI') as client:
                    create=client.return_value.chat.completions.create
                    create.return_value=response
                    ev.execute(folder,'dummy-key');ev.execute(folder,'dummy-key')
                    self.assertEqual(create.call_count,1)
                    request=json.dumps(create.call_args.kwargs['messages'])
                    self.assertNotIn('human_secret_filename',request)
                    self.assertNotIn('2021',request)
                    self.assertNotIn('truth-human',request)
                    self.assertNotIn('dummy-key',(folder/'run.json').read_text())


if __name__=='__main__':unittest.main()
