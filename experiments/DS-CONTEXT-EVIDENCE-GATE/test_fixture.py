"""Literal synthetic fixtures only. Never calls the registered world generator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import experiment
import guards
from learner import Evidence


class Fixtures(unittest.TestCase):
    def test_forecast_is_read_only_and_switch_requires_sustained_evidence(self):
        m = Evidence("gate")
        m.age = 16
        m.fast_seen = 16
        x = (1., 0., 0., 1.)
        before = m.state_bytes()
        self.assertEqual(m.forecast(x)[0], m.predict(x))
        self.assertEqual(before, m.state_bytes())
        for _ in range(7):
            self.assertFalse(m.observe(x, 2., (0., 2., None)))
        self.assertTrue(m.observe(x, 2., (0., 2., None)))
        self.assertIsNotNone(m.saved)
        self.assertEqual(m.adv, [0., 0.])
        self.assertEqual(m.age, 0)

    def test_surprise_alone_does_not_switch_gate(self):
        gate, cusum = Evidence("gate"), Evidence("cusum")
        for m in (gate, cusum):
            m.age = 16
            m.fast_seen = 16
        x = (1., 0., 0., 1.)
        self.assertFalse(gate.observe(x, 4., (0., 0., None)))
        self.assertTrue(cusum.observe(x, 4., (0., 0., None)))

    def test_literal_stream_and_summary(self):
        x = (1., 0., 0., 1.)
        a, b = (x, 1.), (x, -1.)
        phases = [[a, a, a], [b, b, b], [a, a, a]]
        probes = [[a, a], [b, b]]
        c = guards.read(guards.ROOT / "config.json")
        c["early"] = 2
        methods = {k: experiment.evaluate(k, phases, probes, c) for k in experiment.METHODS}
        self.assertEqual(methods["gate"]["fast_updates"], 9)
        self.assertEqual(methods["fresh"]["updates"], 3)
        self.assertGreater(methods["gate"]["trial_predictions"], 0)
        rows = [{"regime": r, "methods": methods} for r in experiment.REGIMES for _ in range(2)]
        summary = experiment.summarize(rows, c)
        self.assertIn("supported", summary["decision"])
        self.assertEqual(summary["noise"]["switch_rate"]["gate"]["n"], 2)

    def test_world_denied_before_rng(self):
        with patch.object(experiment, "authorize", side_effect=ValueError("denied")), \
             patch.object(experiment.random, "Random", side_effect=AssertionError("RNG reached")):
            with self.assertRaisesRegex(ValueError, "denied"):
                experiment.world(0, "noise", {}, scope="DEV", receipt_path=None)

    def test_receipt_scopes_and_exact_hashes(self):
        dev = dict(role="POPPER", reviewer="fixture", independent=True, decision="PASS",
                   scope="DEV", registration_sha256="reg")
        test = dict(dev, scope="TEST", gate_sha256="gate")
        guards.receipt_check(dev, "DEV", "reg")
        guards.receipt_check(test, "TEST", "reg", "gate")
        for receipt, scope, reg, gate in ((dev, "TEST", "reg", "gate"),
                                          (test, "DEV", "reg", None),
                                          (test, "TEST", "reg", "changed"),
                                          (dev, "DEV", "changed", None)):
            with self.assertRaises(ValueError):
                guards.receipt_check(receipt, scope, reg, gate)

    def test_gate_forecast_and_evidence_binding(self):
        c = guards.read(guards.ROOT / "config.json")
        receipt = dict(role="POPPER", reviewer="fixture", independent=True, decision="PASS",
                       scope="DEV", registration_sha256="reg")
        resources = dict(cpu_s=1., wall_s=1., rss_bytes=100, state_bytes=100)
        rows = [{"seed": s, "regime": r, "methods": dict.fromkeys(experiment.METHODS, {})}
                for s in c["dev_seeds"] for r in experiment.REGIMES]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            (p / "summary.json").write_text("{}", encoding="utf-8")
            dev = dict(status="COMPLETE", scope="DEV", registration_sha256="reg", receipt=receipt,
                       life_count=len(rows), resources=resources,
                       rows_sha256=guards.digest((p / "rows.jsonl").read_bytes()),
                       summary_sha256=guards.digest((p / "summary.json").read_bytes()))
            guards.write(p / "result.json", dev)
            self.assertEqual(guards.verify_evidence(p / "result.json"), dev)
            gate = guards.make_gate(dev, guards.digest((p / "result.json").read_bytes()), c, "reg")
            self.assertTrue(gate["pass"])
            self.assertEqual(gate["forecast"]["cpu_s"], 11.)
            guards.write(p / "gate.json", gate)
            test_receipt = dict(receipt, scope="TEST",
                                gate_sha256=guards.digest((p / "gate.json").read_bytes()))
            guards.write(p / "receipt.json", test_receipt)
            with patch.object(guards, "registration", return_value="reg"):
                guards.authorize("TEST", p / "receipt.json", p / "gate.json", p / "result.json")
                with (p / "gate.json").open("ab") as f:
                    f.write(b" ")
                with self.assertRaisesRegex(ValueError, "gate mismatch"):
                    guards.authorize("TEST", p / "receipt.json", p / "gate.json", p / "result.json")
            dev["resources"] = dict(resources, cpu_s=100.)
            self.assertFalse(guards.make_gate(dev, "hash", c, "reg")["pass"])
            (p / "summary.json").write_text("{} ", encoding="utf-8")
            with self.assertRaises(ValueError):
                guards.verify_evidence(p / "result.json")

    def test_registration_and_seed_separation(self):
        self.assertEqual(len(guards.registration()), 64)
        c = guards.read(guards.ROOT / "config.json")
        seeds = c["dev_seeds"] + c["test_seeds"]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(set(seeds).isdisjoint({81001, 81002, *range(92001, 92017),
                                               183001, 183002, *range(194001, 194017)}))


if __name__ == "__main__":
    unittest.main()
