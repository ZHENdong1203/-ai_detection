import unittest
from detection.heldout import evaluation_audit, exclusion_report
class Modes(unittest.TestCase):
    def test_modes(self):
        p={'development_image_ids':['i'],'development_paper_ids':['p']}
        a=[{'image_id':'i','paper_id':'p','dataset':'A'}]
        self.assertEqual(evaluation_audit(p,a,'exploration')['overlap_images'],1)
        with self.assertRaises(ValueError): evaluation_audit(p,a,'strict')
        b=[{'image_id':'j','paper_id':'q','dataset':'B'}]
        self.assertEqual(evaluation_audit(p,b,'strict')['overlap_papers'],0)
        with self.assertRaises(ValueError): evaluation_audit(p,b,'exploration')
    def test_exclusions(self):
        rows=[{'image_id':'i','paper_id':'p'},{'image_id':'j','paper_id':'p'},{'image_id':'k'},{'image_id':'l','paper_id':'q'}]
        remaining,counts=exclusion_report(rows,rows[:1])
        self.assertEqual(counts,dict(image_overlap=1,paper_overlap=1,missing_id=1,retained=1))
