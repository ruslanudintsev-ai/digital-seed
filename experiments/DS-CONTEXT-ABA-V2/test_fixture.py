"""Fabricated arrays and fabricated receipts only. Never instantiate a registered world."""
import copy
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiment import METHODS, REGIMES, ambiguity, evaluate, mse, paired_ci, speed, summarize, world
from guards import authorize, digest, make_gate, read, receipt_check, write
from learner import Learner, solve

C = read(Path(__file__).with_name("config.json"))
X = (1.0, -0.5, 1.2, 1.0)


def receipt(scope="DEV", reg="r", gate=None):
    r = {"role": "POPPER", "reviewer": "fabricated fixture", "independent": True,
         "decision": "PASS", "scope": scope, "registration_sha256": reg}
    if scope == "TEST":
        r["gate_sha256"] = gate
    return r


class LearnerFixture(unittest.TestCase):
    def test_sign_routes_one_update_without_phase_information(self):
        m = Learner("sign", C)
        negative = (1., 0., -0.1, 1.)
        zero = (1., 0., 0., 1.)
        positive = (1., 0., 0.1, 1.)
        self.assertEqual([m.route(x) for x in (negative, zero, positive)], [0, 1, 1])
        m.observe(negative, -2.)
        m.observe(positive, 2.)
        m.observe(zero, 2.)
        self.assertEqual([b.mass for b in m.banks], [1., 2.])
        self.assertLess(m.predict(negative), 0.)
        self.assertGreater(m.predict(positive), 0.)
        self.assertLess(m.state_bytes(), C["state_bytes"])

    def test_primary_contrasts_and_equivalence(self):
        c = dict(C, bootstrap=20)
        samples = [(X, 1.)] * 32
        probes = [[(X, 1.)], [(X, -1.)]]
        methods = {kind: evaluate(kind, [samples] * 3, probes, [], c) for kind in METHODS}
        rows = [{"regime": "cue", "methods": copy.deepcopy(methods)} for _ in range(2)]
        for row in rows:
            s = row["methods"]
            s["sign"]["frozen"]["1"]["A"] = s["select"]["frozen"]["1"]["A"]
            s["sign"]["phases"]["2"]["early_mse"] = s["select"]["phases"]["2"]["early_mse"]
        cue = summarize(rows, c)["cue"]
        self.assertTrue(cue["sign_equivalent"])
        self.assertFalse(cue["primary_supported"])
        for row in rows:
            row["methods"]["sign"]["frozen"]["1"]["A"] += 0.2
            row["methods"]["sign"]["phases"]["2"]["early_mse"] += 0.2
        cue = summarize(rows, c)["cue"]
        self.assertTrue(cue["primary_supported"])
        self.assertFalse(cue["sign_equivalent"])

    def test_ridge_and_causality(self):
        self.assertEqual(solve([[2., 0.], [0., 3.]], [3., 8.], 1.), [1., 2.])
        self.assertEqual(list(inspect.signature(Learner.predict).parameters), ["self", "x"])
        self.assertEqual(list(inspect.signature(Learner.observe).parameters), ["self", "x", "y"])
        m = Learner("cumulative", C)
        self.assertEqual(m.predict(X), 0)
        m.observe(X, 2)
        before = copy.deepcopy(m.__dict__)
        self.assertGreater(m.predict(X), 0)
        mse(m, [(X, 99.)])
        ambiguity(m, [(X, 3.)])
        self.assertEqual(m.__dict__["banks"][0].__dict__, before["banks"][0].__dict__)

    def test_birth_and_bounded_state(self):
        m = Learner("select", C)
        for _ in range(20):
            m.observe(X, 0.)
        for _ in range(C["birth_run"]):
            m.observe(X, 10.)
        self.assertEqual(m.live, 2)
        for i in range(1000):
            m.observe(X, float(i % 2))
        self.assertLess(m.state_bytes(), C["state_bytes"])
        self.assertEqual(len(m.banks), 2)

    def test_paired_bound_and_speed(self):
        m = Learner("select", C)
        m.observe(X, 2.)
        a = ambiguity(m, [(X, 3.)])
        self.assertGreaterEqual(a["paired_mse"], a["irreducible_paired_mse"])
        self.assertIsNone(speed([1.] * 32))
        self.assertEqual(speed([0.] * 32), 32)
        ci = paired_ci([2., 2.], C)
        self.assertEqual((ci["lo"], ci["hi"]), (2., 2.))

    def test_evaluator_on_fabricated_arrays(self):
        c = dict(C, bootstrap=20)
        a = [(X, 1.), ((-1., 0., -1., 1.), -1.)] * 16
        b = [(x, -y) for x, y in a]
        probes = [[(X, 1.)], [(X, -1.)]]
        rows = []
        for regime in REGIMES:
            for seed in (-1, -2):
                methods = {kind: evaluate(kind, [a, b, a], probes,
                           [(X, 1.)] if regime == "ambiguous" else [], c)
                           for kind in METHODS}
                self.assertEqual(set(methods["fresh"]["phases"]), {"2"})
                rows.append({"seed": seed, "regime": regime, "methods": methods})
        result = summarize(rows, c)
        self.assertIn("return_vs_equal", result["cue"]["paired"])
        self.assertIn("select_false_switch_rate", result["noise"])
        self.assertIn("paired_excess", result["ambiguous"]["methods"]["select"]["1"])


class GateFixture(unittest.TestCase):
    def test_world_rejected_before_rng(self):
        with patch("experiment.authorize", side_effect=ValueError("denied")), patch("experiment.random.Random") as rng:
            with self.assertRaisesRegex(ValueError, "denied"):
                world(C["dev_seeds"][0], "cue", C, scope="DEV", receipt_path=None)
            rng.assert_not_called()
        with patch("experiment.authorize"), patch("experiment.random.Random") as rng:
            with self.assertRaisesRegex(ValueError, "outside authorized"):
                world(C["test_seeds"][0], "cue", C, scope="DEV", receipt_path=None)
            rng.assert_not_called()

    def dev(self):
        return {"status": "COMPLETE", "scope": "DEV", "registration_sha256": "r",
                "receipt": receipt(), "life_count": 3 * len(C["dev_seeds"]),
                "resources": {"cpu_s": 1., "wall_s": 1., "rss_bytes": 1000, "state_bytes": 1000}}

    def test_scope_and_missing_receipt(self):
        receipt_check(receipt(), "DEV", "r")
        for r in (None, receipt(), receipt("TEST", gate="wrong")):
            with self.assertRaises(ValueError):
                receipt_check(r, "TEST", "r", "gate")
        receipt_check(receipt("TEST", gate="gate"), "TEST", "r", "gate")
        with self.assertRaises(ValueError):
            receipt_check(receipt(), "DEV", "different")

    def test_forecast_and_exact_gate_binding(self):
        dev = self.dev()
        gate = make_gate(dev, "hash", C, "r")
        self.assertTrue(gate["pass"])
        dev["resources"]["cpu_s"] = 299.
        self.assertFalse(make_gate(dev, "hash", C, "r")["pass"])
        with tempfile.TemporaryDirectory() as d, patch("guards.registration", return_value="r"):
            p = Path(d)
            (p / "rows.jsonl").write_bytes(b"fabricated rows")
            (p / "summary.json").write_bytes(b"fabricated summary")
            dev = self.dev()
            dev.update(rows_sha256=digest(b"fabricated rows"), summary_sha256=digest(b"fabricated summary"))
            write(p / "dev.json", dev)
            write(p / "gate.json", make_gate(dev, digest((p / "dev.json").read_bytes()), C, "r"))
            gh = digest((p / "gate.json").read_bytes())
            write(p / "receipt.json", receipt("TEST", gate=gh))
            authorize("TEST", p / "receipt.json", p / "gate.json", p / "dev.json")
            write(p / "receipt.json", receipt())
            with self.assertRaises(ValueError):
                authorize("TEST", p / "receipt.json", p / "gate.json", p / "dev.json")
            write(p / "receipt.json", receipt("TEST", gate=gh))
            (p / "gate.json").write_bytes((p / "gate.json").read_bytes() + b" ")
            with self.assertRaises(ValueError):
                authorize("TEST", p / "receipt.json", p / "gate.json", p / "dev.json")
            (p / "rows.jsonl").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                authorize("TEST", p / "receipt.json", p / "gate.json", p / "dev.json")


if __name__ == "__main__":
    unittest.main()
