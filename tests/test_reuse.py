import unittest
from digital_seed.reuse import environment
class ReuseTests(unittest.TestCase):
    def test_distinct_heldout(self):
        tr,ref,te,shapes=environment(20270205);self.assertEqual(len(shapes),12);self.assertEqual(len(tr),12)
        self.assertEqual({k for phase in tr for _,k,_ in phase},{0,1})
        self.assertEqual({k for _,k,_ in te},{2,3})
        self.assertTrue(all(len(set(a)&set(b))<=2 for i,a in enumerate(shapes) for b in shapes[:i]))
