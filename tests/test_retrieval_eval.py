import math
import unittest
from retrieval_eval import evaluate


def case(ranked, relevant, q='q1'):
    return dict(query_id=q, ranked_ids=ranked, relevant_ids=relevant)


class RetrievalTests(unittest.TestCase):
    def test_perfect(self):
        m=evaluate([case(['a','b'],['a','b'])],2)['macro']
        self.assertEqual(list(m.values()),[1,1,1,1,None])
    def test_miss(self):
        m=evaluate([case(['x'],['a'])],1)['macro']
        self.assertEqual(m['recall_at_k'],0)
        self.assertEqual(m['ndcg_at_k'],0)
    def test_partial(self):
        m=evaluate([case(['x','a'],['a','b'])],2)['macro']
        self.assertEqual(m['precision_at_k'],.5)
        self.assertEqual(m['recall_at_k'],.5)
        self.assertEqual(m['reciprocal_rank_at_k'],.5)
        self.assertAlmostEqual(m['ndcg_at_k'],(1/math.log2(3))/(1+1/math.log2(3)))
    def test_short_result(self):
        self.assertEqual(evaluate([case(['a'],['a'])],4)['macro']['precision_at_k'],.25)
    def test_truncate(self):
        self.assertEqual(evaluate([case(['x','a'],['a'])],1)['macro']['recall_at_k'],0)
    def test_abstention(self):
        m=evaluate([case([],[], 'a'),case(['x'],[],'b')],2)['macro']
        self.assertEqual(m['unanswerable_abstention_rate'],.5)
        self.assertIsNone(m['recall_at_k'])
    def test_answerable_abstain(self):
        r=evaluate([case([],['a'])],2)['per_query'][0]
        self.assertTrue(r['abstained']);self.assertEqual(r['recall_at_k'],0)
    def test_macro(self):
        m=evaluate([case(['a'],['a'],'a'),case(['x'],['b'],'b'),case([],[],'c')],1)['macro']
        self.assertEqual(m['recall_at_k'],.5); self.assertEqual(m['unanswerable_abstention_rate'],1)
    def test_duplicate_rank(self):
        with self.assertRaises(ValueError):evaluate([case(['a','a'],['a'])])
    def test_duplicate_relevant(self):
        with self.assertRaises(ValueError):evaluate([case(['a'],['a','a'])])
    def test_duplicate_query(self):
        with self.assertRaises(ValueError):evaluate([case([],[]),case([],[])])
    def test_invalid_k(self):
        for k in (True,0,1001,1.5):
            with self.subTest(k=k),self.assertRaises(ValueError):evaluate([case([],[])],k)
    def test_invalid_ids(self):
        for ids in ([''],[1],'a'):
            with self.subTest(ids=ids),self.assertRaises(ValueError):evaluate([case(ids,[])])
    def test_invalid_shape(self):
        for x in ([],{},[{}]):
            with self.subTest(x=x),self.assertRaises(ValueError):evaluate(x)

if __name__=='__main__':unittest.main()
