import unittest
import numpy as np
from digital_seed.glyphs import GlyphNet,NPIX,NOUT,TRAIN_FONTS,TEST_FONTS
class GlyphTests(unittest.TestCase):
    def test_disjoint_fonts(self):
        self.assertFalse(set(TRAIN_FONTS)&set(TEST_FONTS))
    def test_frozen_probe_and_budget(self):
        n=GlyphNet(1,'static');x=np.tile([0.,1.],NPIX//2).astype(np.float32);before=n.state()
        a,s=n.run(x);self.assertEqual(len(a),NOUT);self.assertEqual(s.shape,(100,NOUT))
        self.assertEqual(before,n.state());n.run(x,learn=True)
        self.assertEqual(n.layer.mask.sum(),NOUT*32)
        self.assertTrue(np.allclose(n.layer.w.sum(axis=1),1))
        self.assertTrue(np.all(n.layer.w[~n.layer.mask]==0))
    def test_fixed_immutable(self):
        n=GlyphNet(1,'fixed');before=n.state();n.run(np.ones(NPIX,np.float32),learn=True);self.assertEqual(before,n.state())

