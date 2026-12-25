"""Literal fixtures only. No registered worlds are generated."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import experiment
import guards
from learner import Evidence
from legacy import Bank


class Fixtures(unittest.TestCase):
    def prepared(self, detector):
        m = Evidence(detector)
        m.saved = Bank(4, 1.0)
        m.age = m.fast_seen = 16
        m.cusum = 6.0
        return m

    def test_conflicting_rank_simultaneous_trigger(self):
        x = (1., 0., 0., 1.)
        for detector in ("gate", "cusum"):
            m = self.prepared(detector)
            m.adv = [0.2, 0.3]
            m.runs = [7, 1]
            self.assertEqual(m.observe(x, 0., (3., 2., 0.)), "fast")
            self.assertIsNotNone(m.saved)
            self.assertEqual(m.runs, [0, 0])

    def test_saved_eligible_and_shared_fallback(self):
        x = (1., 0., 0., 1.)
        for detector in ("gate", "cusum"):
            m = self.prepared(detector)
            m.adv = [0.1, 0.5]
            m.runs = [0, 7]
            self.assertEqual(m.observe(x, 0., (3., 2., 0.)), "saved")
        m = self.prepared("cusum")
        m.adv = [0., 0.1]
        self.assertEqual(m.observe(x, 0., (3., 2., 0.)), "saved")

    def test_trigger_difference_and_saved_intervention(self):
        x = (1., 0., 0., 1.)
        gate, cusum = self.prepared("gate"), self.prepared("cusum")
        self.assertIsNone(gate.observe(x, 0., (3., 2., 0.)))
        self.assertEqual(cusum.observe(x, 0., (3., 2., 0.)), "saved")
        on, off = self.prepared("gate"), self.prepared("gate")
        for m in (on, off):
            m.adv = [0.2, 0.3]
            m.runs = [0, 7]
        off.saved_enabled = False
        self.assertEqual(on.forecast(x), off.forecast(x))
        self.assertEqual(on.observe(x, 0., (3., 2., 0.)), "saved")
        self.assertIsNone(off.observe(x, 0., (3., 2., 0.)))
        self.assertEqual(off.fast_seen, on.fast_seen)

    def test_read_only_forecast_and_literal_stream(self):
        m = Evidence("gate")
        before = m.state_bytes()
        x = (1., 0., 0., 1.)
        self.assertEqual(m.forecast(x), (0., 0., None))
        self.assertEqual(before, m.state_bytes())
        a, b = (x, 1.), (x, -1.)
        phases = [[a, a, a], [b, b, b], [a, a, a]]
        probes = [[a, a], [b, b]]
        c = dict(guards.read(guards.ROOT / "config.json"), early=2)
        methods = {k: experiment.evaluate(k, phases, probes, c) for k in experiment.METHODS}
        self.assertEqual(methods["gate"]["fast_updates"], 9)
        self.assertEqual(methods["fresh"]["updates"], 3)
        for p in ("0", "1"):
            for k in ("phases", "frozen"):
                self.assertEqual(methods["gate"][k][p], methods["saved_off"][k][p])
        phase = methods["gate"]["phases"]["2"]
        self.assertAlmostEqual(phase["early"], (phase["first"] + phase["after_feedback"]) / 2)
        for method in methods.values():
            for phase in method["phases"].values():
                self.assertEqual(sum(phase["prediction_sources"].values()), 3)
        rows = [{"regime": r, "methods": methods} for r in experiment.REGIMES for _ in range(2)]
        summary = experiment.summarize(rows, c)
        self.assertIn("supported", summary["decision"])
        self.assertIsNone(summary["switch_ambiguous"]["paired"]["gate_A_1_saved"])

    def test_receipt_scopes_and_world_denial(self):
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
        with patch.object(experiment, "authorize", side_effect=ValueError("denied")), \
             patch.object(experiment.random, "Random", side_effect=AssertionError("RNG reached")):
            with self.assertRaisesRegex(ValueError, "denied"):
                experiment.world(0, "noise", {}, scope="DEV", receipt_path=None)

    def test_gate_binding(self):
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
            gate = guards.make_gate(guards.verify_evidence(p / "result.json"),
                                    guards.digest((p / "result.json").read_bytes()), c, "reg")
            self.assertTrue(gate["pass"])
            self.assertEqual(gate["forecast"]["cpu_s"], 11.)
            guards.write(p / "gate.json", gate)
            guards.write(p / "receipt.json", dict(receipt, scope="TEST",
                         gate_sha256=guards.digest((p / "gate.json").read_bytes())))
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

    def test_exact_registration(self):
        self.assertEqual(len(guards.registration()), 64)


if __name__ == "__main__":
    unittest.main()
