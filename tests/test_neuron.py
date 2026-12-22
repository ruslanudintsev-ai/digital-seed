import math
import tempfile
import unittest
from pathlib import Path
from digital_seed.neuron import Cell, SPECS, hh_rates, hh_rhs, hh_currents, rk4, izh_rhs
from digital_seed.lab_session import LabSession, replay


class NeuronPreparationTests(unittest.TestCase):
    def test_lif_exact_subthreshold(self):
        c=Cell("lif")
        for _ in range(200):c.step(50)
        self.assertAlmostEqual(c.y[0],-60-5*math.exp(-10/20),places=9)
        self.assertEqual(c.spikes,0)

    def test_lif_analytic_spike_and_refractory(self):
        c=Cell("lif");events=[]
        for _ in range(1000):events.extend(c.step(300)["spikes_ms"])
        expected=20*math.log(2)
        self.assertAlmostEqual(events[0],expected,places=8)
        self.assertAlmostEqual(events[1]-events[0],expected+2,places=8)

    def test_hh_stable_limits_and_current_balance(self):
        self.assertAlmostEqual(hh_rates(-40)[0][0],1.)
        self.assertAlmostEqual(hh_rates(-55)[2][0],.1)
        c=Cell("hh")
        ina,ik,il=hh_currents(c.y,c.params)
        self.assertAlmostEqual(c.params["C"]*hh_rhs(c.y,4,c.params)[0],4-ina-ik-il)
        for _ in range(600):c.step(10)
        self.assertTrue(all(0<=x<=1 for x in c.y[1:]))

    def test_hh_independent_adaptive_solver_short_trace(self):
        try:
            from scipy.integrate import solve_ivp
        except ImportError:
            self.skipTest("Optional independent solver unavailable")
        c=Cell("hh")
        y0=c.y
        for _ in range(200):c.step(5)
        ref=solve_ivp(lambda t,y:hh_rhs(y,5,c.params),(0,2),y0,
                      method="DOP853",rtol=1e-11,atol=1e-12)
        self.assertTrue(ref.success)
        for got,expected in zip(c.y,ref.y[:,-1]):
            self.assertAlmostEqual(got,expected,places=5)

    def test_izh_reset_trace_and_short_step_convergence(self):
        c=Cell("izh_rs");events=[]
        for _ in range(600):events.extend(c.step(10)["spikes_ms"])
        self.assertGreater(len(events),0)
        self.assertLess(c.y[0],30)
        c2=Cell("izh_rs",dt=.025);seq=[]
        for _ in range(1200):seq.extend(c2.step(10)["spikes_ms"])
        self.assertEqual(len(seq),len(events))
        self.assertTrue(all(abs(a-b)<.1 for a,b in zip(seq,events)))

    def test_no_prelearned_action_and_parameter_validation(self):
        for kind in SPECS:
            c=Cell(kind);self.assertEqual(c.spikes,0)
            with self.assertRaises(ValueError):c.step(float("nan"))
            p=dict(c.params);p[next(iter(p))]=float("inf")
            with self.assertRaises(ValueError):c.set_params(p)
            self.assertEqual(c.time,0)

    def test_replay_and_exploratory_output(self):
        for kind in SPECS:
            s=LabSession(kind);s.drive(0,10)
            strong={"lif":250,"izh_rs":10,"izh_ib":10,"hh":10}[kind]
            s.drive(strong,80)
            p=dict(s.cell.params);key=next(iter(p));p[key]*=1.01
            s.configure(p);s.drive(-strong,10)
            self.assertEqual(replay(s.snapshot()).samples,s.samples)
            with tempfile.TemporaryDirectory() as td:
                path=s.export(Path(td)/"lab")
                self.assertTrue(path.exists())
                self.assertFalse((Path(td)/".official-runs").exists())
        with self.assertRaises(ValueError):replay({"mode":"official","schema":1})
