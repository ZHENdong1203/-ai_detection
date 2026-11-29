import unittest
from unittest.mock import patch
from detection import annotation_evidence_stats as s

class TestEvidenceStats(unittest.TestCase):
    def test_distribution_deduplicates_per_image(self):
        rows=[{'image_id':'ai1','label':1},{'image_id':'hu1','label':0}]
        with patch.object(s,'evidence_index',return_value={s.task_id('ai1'):{'V1','V3'},s.task_id('hu1'):{'V1'}}):
            result,totals=s.distribution(rows)
        self.assertEqual((totals['AI'],totals['Human']),(1,1))
        self.assertEqual((result[0]['AI异常图片数'],result[0]['Human异常图片数']),(1,1))
        self.assertEqual(result[2]['AI异常图片数'],1)

    def test_binary(self):
        self.assertEqual(s._binary('AI'),1)
        self.assertEqual(s._binary('Human'),0)
        self.assertIsNone(s._binary('unsure'))

if __name__=='__main__': unittest.main()
