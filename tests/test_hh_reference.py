import unittest
from digital_seed.hh_reference import steady, half_point

class HHReferenceTests(unittest.TestCase):
    def test_half_conductance_not_gate_half(self):
        self.assertAlmostEqual(half_point(lambda v:steady(v)[0]**3),-26.55705694,places=6)
        self.assertAlmostEqual(half_point(lambda v:steady(v)[2]**4),-18.88197801,places=6)
        self.assertAlmostEqual(half_point(lambda v:steady(v)[1]),-62.30750178,places=6)
    def test_bracket(self):
        with self.assertRaises(ValueError):half_point(lambda v:.2)
