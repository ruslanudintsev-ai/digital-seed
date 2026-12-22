import unittest
from digital_seed.neuron import Cell, hh_rhs, izh_rhs
from scipy.integrate import solve_ivp
import numpy as np

class IndependentReference(unittest.TestCase):
    def test_hh_spike_waveform_and_event(self):
        c=Cell("hh",dt=.005)
        initial=c.y
        volt=[initial[0]]; ts=[0.]; ev=[]
        for _ in range(4000):
            row=c.step(10);volt.append(row["voltage_mv"]);ts.append(c.time);ev.extend(row["spikes_ms"])
        def event(t,y):return y[0]
        event.direction=1
        result=solve_ivp(lambda t,y:hh_rhs(y,10,c.params),(0,20.000000001),initial,
                         t_eval=ts,events=event,rtol=1e-10,atol=1e-12,method="DOP853",max_step=.02)
        self.assertTrue(result.success)
        self.assertGreater(len(ev),0)
        self.assertEqual(len(ev),len(result.t_events[0]))
        self.assertLess(max(abs(a-b) for a,b in zip(ev,result.t_events[0])),.1)
        self.assertLess(float(np.sqrt(np.mean((np.asarray(volt)-result.y[0])**2))),.1)

    def test_izh_independent_reset_events(self):
        for kind in ("izh_rs","izh_ib"):
            for input_value in (10.,-5.):
                c=Cell(kind,dt=.025);y=c.y
                event_times=[]
                for _ in range(4000):event_times.extend(c.step(input_value)["spikes_ms"])
                t=0.;refs=[]
                def event(t,y):return y[0]-30
                event.direction=1;event.terminal=True
                while t<100:
                    res=solve_ivp(lambda t,y:izh_rhs(y,input_value,c.params),(t,100),y,
                                  events=event,method="DOP853",rtol=1e-10,atol=1e-12,max_step=.05)
                    self.assertTrue(res.success)
                    if not len(res.t_events[0]):break
                    t=float(res.t_events[0][0]);v,u=res.y_events[0][0]
                    refs.append(t);y=(c.params["c"],u+c.params["d"])
                self.assertEqual(len(refs),len(event_times),(kind,input_value))
                self.assertTrue(all(abs(a-b)<=.1 for a,b in zip(refs,event_times)),(kind,refs,event_times))

    def test_protocol_ladders(self):
        for kind,dt in (("lif",.1),("izh_rs",.2),("izh_ib",.2),("hh",.02)):
            c=Cell(kind,dt=dt);c.step(0)
            self.assertAlmostEqual(c.time,dt)
