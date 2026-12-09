import tempfile
import unittest
from pathlib import Path
from hybrid import Store, evaluate, grams, cosine


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/'index.db'
        self.store = Store(self.path)
        self.store.replace('examples/docs')

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_retrieve(self):
        r = self.store.answer('retention period for audit logs',1)
        self.assertEqual(r['evidence'][0]['source'],'security.txt')
        self.assertIn('90 days',r['answer'])

    def test_typo_vector(self):
        self.assertGreater(cosine(grams('authentcation'),grams('authentication')), .5)
        self.assertEqual(self.store.search('multi-factor authentcation',1)[0]['paragraph'],2)

    def test_abstain(self):
        self.assertEqual(self.store.answer('spacecraft launch date')['status'],'insufficient_evidence')
        self.assertEqual(self.store.search('what is the'),[])

    def test_persist(self):
        before = self.store.answer('audit logs')
        other = Store(self.path)
        try: self.assertEqual(other.answer('audit logs'),before)
        finally: other.close()

    def test_citation_tamper(self):
        c = self.store.search('audit logs',1)[0]
        self.assertTrue(self.store.verify(c))
        self.assertFalse(self.store.verify(dict(c,excerpt='invented')))
        self.assertFalse(self.store.verify(dict(c,sha256='wrong')))
        self.assertFalse(self.store.verify({}))

    def test_stale_removed(self):
        folder = Path(self.tmp.name)/'docs'; folder.mkdir()
        c = self.store.search('audit logs',1)[0]
        (folder/'new.txt').write_text('Bananas grow in warm climates.')
        self.assertEqual(self.store.replace(folder),1)
        self.assertFalse(self.store.verify(c))
        self.assertEqual(self.store.search('audit logs'),[])

    def test_invalid_folder_preserves_index(self):
        with self.assertRaises(ValueError): self.store.replace(self.path/'missing')
        self.assertTrue(self.store.search('audit logs'))

    def test_eval(self):
        r = evaluate(self.store,[{'question':'audit logs','expected':[['security.txt',1]]}, {'question':'spacecraft launch date','expected':[]}])
        self.assertEqual((r['recall_at_k'],r['unanswerable_abstention_rate'],r['citation_integrity']),(1,1,1))

    def test_bounds(self):
        with self.assertRaises(ValueError): self.store.search('audit logs',0)
        with self.assertRaises(ValueError): evaluate(self.store,[])

    def test_strict_locator_and_limit(self):
        c = self.store.search('audit logs',1)[0]
        self.assertFalse(self.store.verify(dict(c,paragraph=True)))
        self.assertFalse(self.store.verify(dict(c,paragraph='1')))
        with self.assertRaises(ValueError): self.store.search('audit logs',True)
