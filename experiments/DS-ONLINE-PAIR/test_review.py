"""Independent synthetic checks. Never constructs or steps a World."""
import copy
import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import checkpoint
from learners import Linear, Models, configure
from metrics import time_to_quality
import run
from run import batch, forecast, half, prequential
from test_fixtures import StreamFixture, batch_score


def equal(test, a, b):
    if isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, torch.Tensor):
        test.assertTrue(torch.equal(a, b))
    elif isinstance(a, dict):
        test.assertEqual(set(a), set(b))
        for k in a: equal(test, a[k], b[k])
    elif isinstance(a, (list, tuple)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b): equal(test, x, y)
    else:
        test.assertEqual(a, b)


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls): configure()

    def test_reveal_order(self):
        events = []
        class Spy:
            def __init__(self, name): self.name = name
            def predict(self, a, b):
                events.append(("predict", self.name))
                return 1
            def observe(self, a, b, y):
                events.append(("observe", self.name, y))
        names = ("rawcum_half", "other")
        models = SimpleNamespace(items={k: Spy(k) for k in names})
        def reveal():
            events.append(("reveal",))
            return -1
        p, y = prequential(models, 1, 2, 3, reveal,
                           {k: np.zeros(2) for k in names})
        self.assertEqual(events, [("predict", k) for k in names] +
                         [("reveal",)] + [("observe", k, -1) for k in names])
        self.assertEqual(y, -1)
        self.assertEqual(list(p.values()), [1, 1])

    def test_life_uses_first_stream_example(self):
        # Match World.step's two (key, example) results without a World.
        class SyntheticStream:
            def __init__(self, seed):
                self.q=np.eye(32)
                self.pos=0
            def probes(self, test):
                a=np.arange(32, dtype=float)
                rows=[(a,a,1,np.ones(6),1.),(a,a,-1,np.ones(6),-1.)]
                return {k:([],rows) for k in ("combination","primitive","k1","k2")}
            def step(self):
                self.pos+=1
                a=np.arange(32, dtype=float)
                first=(a,a+1,1,np.ones(6),1.)
                second=(a+10,a+11,-1,np.ones(6),-1.)
                return (((0,1),),first), (((0,2),),second)
        calls=[]
        def guard():
            calls.append(1)
            if len(calls)==2: raise RuntimeError("fixture stop")
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            with patch.object(run.worldmod,"World",SyntheticStream):
                with self.assertRaisesRegex(RuntimeError,"fixture stop"):
                    run.life(17,out,"synthetic",guard,np.zeros(2))
            self.assertEqual(run.read(out/"progress.json")["n"],1)
            with np.load(out/"raw.npz") as raw:
                np.testing.assert_array_equal(raw["online_y"],[1])

    def test_prior_failure_cost_is_carried(self):
        failure=run.read(run.HERE/"failure.v2.json")
        with tempfile.TemporaryDirectory() as tmp:
            book=run.ledger(Path(tmp))
            self.assertEqual(book["spent_cpu_wall_s"],
                             failure["supervised_spent_cpu_wall_s"])
            self.assertEqual(book["phases"],{})
        old=run.read(run.HERE/"registration.v2.json")
        new=run.read(run.REG)
        old_seeds=set(old["dev_seeds"]+old["test_seeds"])
        new_seeds=new["dev_seeds"]+new["test_seeds"]
        self.assertEqual(len(new_seeds),len(set(new_seeds)))
        self.assertTrue(old_seeds.isdisjoint(new_seeds))

    def test_noise_control(self):
        g = np.random.default_rng(714)
        q, _ = np.linalg.qr(g.normal(size=(32, 32)))
        z = g.normal(size=6)
        world = SimpleNamespace(q=q)
        one = np.random.default_rng(11)
        two = np.random.default_rng(11)
        expected = q[:, :6] @ z + (
            .35 * q[:, 6:] @ two.normal(size=26)
            + .10 * two.normal(size=32)) / np.sqrt(2)
        np.testing.assert_allclose(half(world, z, one), expected, atol=1e-14)
        # Independent construction of frame noise and covariance of its mean.
        n = 12000
        noise = (.35 * g.normal(size=(n, 26)) @ q[:, 6:].T
                 + .10 * g.normal(size=(n, 32)))
        noise2 = (.35 * g.normal(size=(n, 26)) @ q[:, 6:].T
                  + .10 * g.normal(size=(n, 32)))
        target = (.35**2 * q[:, 6:] @ q[:, 6:].T + .10**2 * np.eye(32)) / 2
        samples = np.stack([half(world, z, g) - q[:, :6] @ z for _ in range(n)])
        for x in ((noise + noise2) / 2, samples):
            self.assertLess(np.linalg.norm(np.cov(x.T)-target)/np.linalg.norm(target), .09)

    def test_readonly_and_resume(self):
        m = Models(21)
        s = StreamFixture()
        h = np.random.default_rng(13)
        for i in range(18):
            a, b = s.step()
            m.observe(a, b, 1 if i % 2 else -1, h.normal(size=32))
        before = checkpoint.model_state(m)
        a, b = np.random.default_rng(44).normal(size=(2, 32))
        aa, bb = np.tile(a, (4, 1)), np.tile(b, (4, 1))
        for obj in m.items.values():
            batch(obj, aa, bb, bb)
            if isinstance(obj, Linear): self.assertIsNone(obj.m.cache)
        equal(self, before, checkpoint.model_state(m))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture"
            checkpoint.save(p, m, s, h, "synthetic")
            other, stream, rng = Models(21), StreamFixture(), np.random.default_rng(13)
            checkpoint.load(p, other, stream, rng, "synthetic")
            equal(self, checkpoint.model_state(m), checkpoint.model_state(other))
            for i in range(3):
                x, y = s.step()
                xx, yy = stream.step()
                hh, hhh = h.normal(size=32), rng.normal(size=32)
                self.assertEqual(m.predict(x, y, hh), other.predict(xx, yy, hhh))
                m.observe(x, y, 1, hh)
                other.observe(xx, yy, 1, hhh)
            equal(self, checkpoint.model_state(m), checkpoint.model_state(other))
            digest, body = pickle.loads(p.read_bytes())
            state = pickle.loads(body)
            state["models"]["gru_bb"]["neural"]["net"]["out.weight"][0, 0] = float("nan")
            with self.assertRaises(ValueError):
                checkpoint.load_models(Models(21), state["models"])

    def test_measured_cost_and_forecast(self):
        q = time_to_quality([100, 300, 1000], [.89, .91, .92],
                            [[3., 5.], [7., 9.], [12., 15.]])
        self.assertEqual(q["cost"], [12., 15.])
        self.assertEqual(q["confirmed_at"], 1000)
        self.assertTrue(time_to_quality([100, 300], [.91, .89], [[1, 2], [3, 4]])["censored"])
        np.testing.assert_allclose(forecast([10, 20], [1, 2], [3, 4], [5, 6]),
                                   [11+1.25*(24+5+61), 22+1.25*(32+6+61)])

    def test_refresh_after_rejected_reservoir(self):
        g = np.random.default_rng(102)
        obj = Linear("r6native", "m", 31)
        rejected_refresh = False
        for i in range(1100):
            a, b = g.normal(size=(2, 32))
            old_x = obj.x.copy() if (i+1) % 16 == 0 and i >= 512 else None
            obj.predict(a, b)
            obj.observe(a, b, 1 if i % 3 else -1)
            if old_x is not None and np.array_equal(old_x, obj.x):
                self.assertIsNone(obj.m.cache)
                self.assertTrue(np.isfinite(obj.score(a, b)))
                rejected_refresh = True
        self.assertTrue(rejected_refresh)

    def test_checkpoint_after_reservoir_replacement(self):
        def linear_models():
            models = Models(21)
            models.items = {k:v for k,v in models.items.items() if isinstance(v, Linear)}
            return models
        models = linear_models()
        stream = StreamFixture()
        half_rng = np.random.default_rng(13)
        for i in range(540):
            a, b = stream.step()
            models.observe(a, b, 1 if i % 2 else -1, half_rng.normal(size=32))
        for obj in models.items.values():
            self.assertIs(type(obj.m.q), float)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fixture"
            checkpoint.save(path, models, stream, half_rng, "synthetic")
            restored, other, rng = linear_models(), StreamFixture(), np.random.default_rng(13)
            checkpoint.load(path, restored, other, rng, "synthetic")
            equal(self, checkpoint.model_state(models), checkpoint.model_state(restored))

    def test_report_includes_reference_prequential(self):
        names=list(Models(21).items)
        y=np.array([1,-1],dtype=np.int8)
        arrays={"online_y":np.tile(y,5000),
                "online_pred":np.tile(y,5000)[:,None]*np.ones((1,len(names)),dtype=np.int8)}
        for point in run.POINTS:
            for probe in run.PROBES:
                if probe=="k2" and point<300: continue
                arrays[f"{point}_{probe}_y"]=y
                for name in names:
                    arrays[f"{point}_{probe}_{name}"]=y
                    if name.startswith("r6cum"):
                        for diag in ("u","scaled","scaled_u"):
                            arrays[f"{point}_{probe}_{name}_{diag}"]=y
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            reg=out/"registration.json"
            run.write(reg,{"test_seeds":[11]})
            d=out/"test"/"11"
            d.mkdir(parents=True)
            np.savez_compressed(d/"raw.npz",**arrays)
            run.write(d/"complete.json",{"registration":run.sha(reg)})
            run.write(d/"progress.json",{"methods":names,
                "quality_costs_cpu_wall_s":{str(p):{k:[1.,1.] for k in names}
                                            for p in run.POINTS}})
            with patch.object(run,"REG",reg), patch.object(run,"verify",lambda:run.read(reg)):
                run.report(out)
            result=run.read(out/"report.json")
            self.assertEqual(set(result["prequential"]),set(names))
            self.assertEqual(set(result["retention"]),set(names))
            self.assertEqual(len(result["primary"]),4)

    def test_diagnostics_against_batch(self):
        g = np.random.default_rng(81)
        obj = Linear("r6cum", "m", 12)
        x, y = [], []
        for i in range(530):
            a, b = g.normal(size=(2, 32))
            label = 1 if i % 3 else -1
            obj.observe(a, b, label)
            x.append((a+b)/2)
            y.append(label)
        a, b = g.normal(size=(2, 32))
        query = (a+b)/2
        for diag in ("u", "scaled", "scaled_u"):
            B = obj.basis.B
            if diag in ("u", "scaled_u"): B = np.linalg.qr(B, mode="reduced")[0]
            lam = 530/512 if diag in ("scaled", "scaled_u") else 1
            expected = batch_score(np.array(x), np.array(y), B, query, lam)
            self.assertAlmostEqual(obj.score(a,b,diag), expected, delta=1e-8)

    def test_gate_and_approval_on_dummy_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            reg = out/"registration.json"
            run.write(reg, {"dev_seeds":[1, 2, 3]})
            receipt = {"registration":run.sha(reg), "peak_rss":1000,
                       "records":[{"seed":i,"cost":[1., 1.]} for i in (1, 2, 3)]}
            run.write(out/"dev_receipt.json", receipt)
            run.write(out/"budget.json", {"spent_cpu_wall_s":[4.,4.],
                      "phases":{"dev":{"peak_rss":1000}}})
            with patch.object(run, "REG", reg), patch.object(run, "verify"):
                run.gate(out)
                self.assertEqual(run.read(out/"gate.json")["decision"], "PASS")
                review = out/"review.json"
                run.write(review, {"reviewer":"POPPER", "decision":"PASS",
                                   "registration_sha256":"wrong"})
                with self.assertRaises(RuntimeError): run.approved(review)
                run.write(review, {"reviewer":"POPPER", "decision":"PASS",
                                   "registration_sha256":run.sha(reg)})
                run.approved(review)
                run.write(out/"budget.json", {"spent_cpu_wall_s":[3599.,3599.],
                          "phases":{"dev":{"peak_rss":1000}}})
                run.gate(out)
                self.assertEqual(run.read(out/"gate.json")["decision"], "FAIL")


if __name__ == "__main__":
    unittest.main()
