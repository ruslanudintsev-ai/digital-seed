import unittest
import numpy as np
from digital_seed.allen_adaptation import measure


class AdaptationTests(unittest.TestCase):
    def test_no_spikes(self):
        r=measure(np.full(50000,-70.),50000)
        self.assertEqual(r["count"],0)
        self.assertIsNone(r["early_late"])

    def test_detects_increasing_intervals_without_overlap(self):
        dt=.02
        t=np.arange(0,1000,dt)
        v=np.full_like(t,-70.)
        times=[50,80,110,140,190,240,290]
        for p in times:
            v += 100*np.exp(-((t-p)/.5)**2)
        r=measure(v,50000)
        self.assertEqual(r["count"],7)
        self.assertAlmostEqual(r["early_late"]["isi_ms"]["early"],30.)
        self.assertAlmostEqual(r["early_late"]["isi_ms"]["late"],50.)
        self.assertAlmostEqual(r["early_late"]["upstroke_mv_ms"]["change"],0.,places=6)

    def test_fewer_than_seven_spikes_has_no_isi_comparison(self):
        t=np.arange(0,500,.02)
        v=np.full_like(t,-70.)
        for p in [50,80,110,140,190,240]:
            v += 100*np.exp(-((t-p)/.5)**2)
        r=measure(v,50000)
        self.assertEqual(r["count"],6)
        self.assertNotIn("isi_ms",r["early_late"])
