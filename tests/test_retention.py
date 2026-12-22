import unittest
import numpy as np
from digital_seed.retention import *
from digital_seed.retention_spikes import build_e,exposure_e
class RetentionTests(unittest.TestCase):
    def test_ambiguity(self):
        p=patterns(SEEDS[0]);self.assertEqual(len(p),6);self.assertEqual(len(set(p[0])&set(p[2])),2)
    def test_frozen_recall(self):
        n=Network(SEEDS[0],'combined');n.present(vector((0,1,2)));before=n.state();n.recall(vector((0,1)));self.assertEqual(before,n.state())
    def test_meta_positive(self):
        n=Network(SEEDS[0],'metaplasticity')
        for _ in range(40):n.present(vector((0,1,2)))
        before=n.w.copy();n.present(vector((0,1,3)));self.assertFalse(np.array_equal(n.w,before));self.assertTrue(np.all(n.eta/(1+3*n.meta)>0))
    def test_fixed(self):
        n=Network(SEEDS[0],'fixed');n.present(vector((0,1,2)));self.assertFalse(n.w.any())
    def test_replay_no_history(self):
        n=Network(SEEDS[0],'replay');n.rest(40);self.assertFalse(n.replays);n.present(vector((0,1,2)));n.logs.clear();n.rest(40);self.assertTrue(all(k[0]=='internal' for k in n.logs))
    def test_soft_spike_budget(self):
        n=build_e(1,'protected',.1)
        for i,r in enumerate(n.rules[:30]):r.w=260;n.maturity[i]=i/30
        exposure_e(n,())
        self.assertTrue(all(r.w<260 for r in n.rules[:30]))
        self.assertTrue(n.scaling)
