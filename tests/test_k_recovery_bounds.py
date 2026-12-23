import unittest
from digital_seed.k_recovery_bounds import bounds
from digital_seed.k_recovery_replay import advance,peak,gates
from random import Random
class BoundsTests(unittest.TestCase):
    def test_bounds_random_states(self):
        rng=Random(23)
        for v in (-90,-80,-70):
            b=bounds(v,7538.671875,5)
            for _ in range(100):
                initial=tuple(rng.random() for _ in range(3))
                reference=tuple(rng.random() for _ in range(3))
                numerator=peak(advance(initial,v,7538.671875,"human"),40,5,.0625,"human")
                denominator=peak(reference,40,5,.0625,"human")
                self.assertGreaterEqual(numerator/denominator+1e-12,b["lower_ratio_any_initial"])
                denominator=peak((gates(v)[0],reference[1],reference[2]),40,5,.0625,"human")
                self.assertGreaterEqual(numerator/denominator+1e-12,b["lower_ratio_relaxed_activation"])
    def test_voltage_effect(self):
        a=bounds(-80,7538.671875,5)
        b=bounds(-70,7538.671875,5)
        self.assertGreater(a["lower_ratio_relaxed_activation"],b["lower_ratio_relaxed_activation"])
        self.assertLess(a["lower_ratio_any_initial"],.8)