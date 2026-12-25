"""Synthetic fixtures only. No World is constructed."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from learners import Linear, Models, configure, historical, I
import checkpoint
from metrics import ba, indices, primary, equivalent, retention, time_to_quality

class StreamFixture:
    def __init__(self):
        self.seed=42
        self.pos=0
        self.rng=np.random.default_rng(76)
        self.prefix_keys=[]
    def step(self):
        self.pos+=1
        return self.rng.normal(size=(2,32))

def batch_score(x,y,B,query,lam=1):
    Z=x@B
    z=Z-Z.mean(axis=0)
    w=np.linalg.solve(z.T@z+lam*np.eye(B.shape[1]),z.T@(y-y.mean()))
    return float((query@B-Z.mean(axis=0))@w+y.mean())

class Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls): configure()
    def test_exact(self):
        g=np.random.default_rng(1)
        for degenerate in (False,True):
            for view in ("b","m","ab"):
                for mode in ("r6cum","rawcum"):
                    if view=="ab" and mode=="r6cum": continue
                    obj=Linear(mode,view,7)
                    xs=[]; ys=[]
                    for i in range(36):
                        a,b=g.normal(size=(2,32)) if not degenerate else np.ones((2,32))
                        y=1 if i%3 else -1
                        x=obj.feature(a,b)
                        self.assertEqual(obj.predict(a,b),1 if not xs else (1 if obj.score(a,b)>=0 else -1))
                        if xs:
                            B=obj.basis.B if obj.basis else np.eye(len(x))
                            ref=batch_score(np.array(xs),np.array(ys),B,x)
                            self.assertAlmostEqual(obj.score(a,b),ref,delta=1e-8)
                            if view=="m" and mode=="rawcum":
                                ref=batch_score(np.array(xs)*np.sqrt(2),np.array(ys),np.eye(32),x*np.sqrt(2),2)
                                self.assertAlmostEqual(obj.score(a,b),ref,delta=1e-8)
                        obj.observe(a,b,y); xs.append(x.copy()); ys.append(y)
    def test_native_and_reservoir(self):
        g=np.random.default_rng(9)
        old=historical.historical.Learner("r6",77)
        native=Linear("r6native","b",77)
        cum=Linear("r6cum","b",77)
        raw=Linear("rawres","b",77)
        for i in range(540):
            a,b=g.normal(size=(2,32)); y=1 if i%2 else -1
            self.assertEqual(native.predict(a,b),old.predict(b))
            if old.n:
                self.assertAlmostEqual(native.score(a,b),b@old.weight+old.bias,delta=1e-8)
            if i<512: self.assertAlmostEqual(native.score(a,b),cum.score(a,b),delta=1e-8)
            native.observe(a,b,y); old.observe(a,b,y); cum.observe(a,b,y); raw.observe(a,b,y)
            np.testing.assert_array_equal(native.x,raw.x)
            np.testing.assert_array_equal(native.y,raw.y)
            self.assertEqual(native.rng.bit_generator.state,old.rng.bit_generator.state)
            self.assertEqual(native.rng.bit_generator.state,raw.rng.bit_generator.state)
    def test_resume_and_readonly(self):
        models=Models(16); stream=StreamFixture(); half=np.random.default_rng(3)
        def advance(m,s,h):
            a,b=s.step(); x=h.normal(size=32)
            p=m.predict(a,b,x)
            m.observe(a,b,1,x)
            return p
        for _ in range(17): advance(models,stream,half)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"state"
            checkpoint.save(p,models,stream,half,"fixture")
            other=Models(16); s=StreamFixture(); h=np.random.default_rng(3)
            checkpoint.load(p,other,s,h,"fixture")
            for _ in range(3):
                self.assertEqual(advance(models,stream,half),advance(other,s,h))
            with self.assertRaises(ValueError): checkpoint.load(p,other,s,h,"wrong")
            p.write_bytes(p.read_bytes()[:-10])
            with self.assertRaises(Exception): checkpoint.load(p,other,s,h,"fixture")
    def test_metrics(self):
        self.assertEqual(ba([1,-1],[1,-1]),1)
        with self.assertRaises(ValueError): ba([1],[1])
        idx=indices(8)
        self.assertTrue(primary(np.ones(8)*.02,idx)["supported"])
        self.assertTrue(equivalent(np.zeros(8),idx)["equivalent"])
        self.assertFalse(retention(np.ones(8),np.zeros(8),idx)["guard_pass"])
        self.assertEqual(time_to_quality([1,2],[.9,.9],[1,2])["point"],1)

if __name__=="__main__": unittest.main()

