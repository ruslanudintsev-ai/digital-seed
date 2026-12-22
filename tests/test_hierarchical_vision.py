import unittest
import numpy as np
from digital_seed.hierarchical_vision import Hierarchy
class HierarchyTests(unittest.TestCase):
 def test_budget(self):
    for mode in ('narrow-fixed','overlap-learn','feedback-learn'):
        n=Hierarchy(1,mode);self.assertEqual(n.edges,4096);self.assertTrue(np.all(n.src<384))
        for j in range(128):self.assertEqual(len(set(n.src[j])),32)
 def test_probe_and_learning(self):
    n=Hierarchy(1,'feedback-learn');x=np.ones(256,np.float32);before=n.state();a,s=n.run(x);self.assertEqual(before,n.state());self.assertEqual(s.shape,(100,128));self.assertGreater(a.sum(),0)
    n.run(x,learn=True);self.assertNotEqual(before,n.state());self.assertTrue(np.all(np.isfinite(n.w)))
    self.assertTrue(np.allclose(np.where(n.sign==1,n.w,0).sum(axis=1),np.repeat([28.,42.],64)))

