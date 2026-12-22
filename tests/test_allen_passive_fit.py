import unittest
import numpy as np
from digital_seed.allen_passive_fit import fit_passive, replay
from digital_seed.neuron import SPECS


class PassiveFitTests(unittest.TestCase):
    def test_recovers_known_rc(self):
        currents = np.array([-100., -50., -20.])
        t = np.arange(1., 101.)
        deltas = currents[:,None]*.135*(-np.expm1(-t[None,:]/12.))
        fit = fit_passive(currents,t,deltas)
        self.assertAlmostEqual(fit["R"],135.,places=6)
        self.assertAlmostEqual(fit["tau"],12.,places=6)
        self.assertLess(fit["early_rmse_mv"],1e-7)

    def test_rejects_positive_fit_input(self):
        with self.assertRaises(ValueError):
            fit_passive([-50,50],[1,2],[[0,0],[0,0]])

    def test_constant_lif_has_no_isi_adaptation(self):
        p = dict(SPECS["lif"].params)
        phases={"prepulse":{"start_ms":5,"duration_ms":10,"current_pA":50},
                "main":{"start_ms":1020,"duration_ms":1000,"current_pA":240}}
        r = replay(p,phases)
        self.assertEqual(r["spikes"],46)
        self.assertAlmostEqual(r["early_isi_ms"],r["late_isi_ms"],places=8)
