"""Synthetic-only checks for scope, exact-byte binding and own-action accounting."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.minigrid_pilot.fixture import Fixture, Step
from experiments.minigrid_pilot import runner as common
from experiments.minigrid_pilot.learners import TableQ, encode, state_hash
from . import runner as v
from .scope import verify_binding, verify_scope

SPEC = {"horizon": 4, "checkpoints": [0, 4, 16], "probe_episodes": 2,
        "epsilon_start": 1.0, "epsilon_end": 0.1, "epsilon_decay_steps": 12,
        "dev_seeds": [11], "test_seeds": [12]}


class SuccessFixture(Fixture):
    def step(self, action):
        self.t += 1
        done = self.t == 2
        return Step(self.frame(), float(done), done, False, "success" if done else "ongoing")


class NullRecorder:
    def save(self, *args):
        pass


def review(lock, phase, binding=None):
    result = {"reviewer": "POPPER", "decision": "PASS", "lock_sha256": lock,
              "phases": [phase], "evidence": "synthetic test attestation"}
    if binding is not None:
        result.update(binding)
    return result


def synthetic_dev(root, lock, dev_review_hash):
    # Artificially set probe outcomes to exercise the passing gate, never a MiniGrid result.
    life = v.life_run(11, SPEC, SuccessFixture, common.Budget(), NullRecorder())
    for row in life["methods"]["random"]["16"]["empty"]["episodes"]:
        row["success"] = False
    trace = b'{"synthetic":true}\n'
    (root / "trace.jsonl").write_bytes(trace)
    result = {"phase": "dev", "status": "COMPLETE", "lock_sha256": lock,
              "lives": [life], "summary": v.summarize([life], SPEC),
              "resources": {"cpu_seconds": 1, "wall_seconds": 1, "peak_rss_bytes": 100},
              "trace": {"sha256": common.sha(trace)}}
    common.write_json(root / "results.json", result)
    raw = (root / "results.json").read_bytes()
    common.write_json(root / "receipt.json",
                      v.receipt("dev", lock, dev_review_hash, common.sha(raw), common.sha(trace), True))
    return v.verify_dev(root, lock, dev_review_hash, SPEC)


class ScopeTests(unittest.TestCase):
    def test_scope_is_independent_and_closed(self):
        lock = "a" * 64
        binding = {k: "b" * 64 for k in ("dev_receipt_sha256", "results_sha256", "trace_sha256")}
        dev, test = review(lock, "dev"), review(lock, "test", binding)
        verify_scope(dev, lock, "dev")
        verify_scope(test, lock, "test")
        verify_binding(test, binding)
        for candidate, phase in [
            (dev, "test"), (test, "dev"), ({**dev, "phases": ["dev", "test"]}, "dev"),
            ({**dev, "results_sha256": None}, "dev"), ({**dev, "lock_sha256": "c" * 64}, "dev"),
            ({**dev, "decision": "REVISE"}, "dev"), ({**test, "evidence": " "}, "test"),
            ({**test, "phases": ["test", "dev"]}, "test"), ({**test, "extra": True}, "test"),
        ]:
            with self.subTest(candidate=candidate, phase=phase), self.assertRaises(ValueError):
                verify_scope(candidate, lock, phase)
        for key in binding:
            for value in (None, "", "x" * 64, 123):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    verify_scope({**test, key: value}, lock, "test")
            missing = dict(test)
            del missing[key]
            with self.assertRaises(ValueError):
                verify_scope(missing, lock, "test")
            with self.assertRaises(ValueError):
                verify_binding({**test, key: "c" * 64}, binding)


class PilotTests(unittest.TestCase):
    def test_accounting_and_frozen_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            recorder = v.Recorder(path)
            try:
                life = v.life_run(11, SPEC, SuccessFixture, common.Budget(), recorder)
                v.validate([life], [11], SPEC)
                receipt = recorder.receipt()
            finally:
                recorder.close()
            raw = path.read_bytes()
            self.assertEqual(common.sha(raw), receipt["sha256"])
            traces = [json.loads(line) for line in raw.splitlines()]
            for method in v.METHODS:
                m = life["methods"][method]
                self.assertEqual(m["first_success_episode"], 0)
                self.assertEqual(m["success_count"], 8)
                self.assertEqual(m["checkpoints"]["16"]["updates"], 32)
                selected = [r for r in traces if r["identity"]["kind"] == "training"
                            and r["identity"]["method"] == method]
                self.assertCountEqual([s for r in selected for s in r["identity"]["selection"]],
                                      ["first", "middle", "final", "first_success"])
            for row in traces:
                for step in row["steps"]:
                    self.assertIn("action", step)
                    self.assertIn("reward", step)
                    self.assertNotIn("observation", step)
                    self.assertNotIn("next_observation", step)
            agent = TableQ()
            obs = Fixture("empty", 4).reset(1)
            agent.update(encode(obs), 0, 1.0, encode(obs), True)
            before = state_hash(agent)
            v.probe(agent, Fixture, "empty", 11, 2, 4, common.Budget(), NullRecorder(), "table", 0)
            self.assertEqual(before, state_hash(agent))

    def test_failure_and_limits(self):
        class Failure(Fixture):
            def step(self, action):
                self.t += 1
                done = self.t == self.horizon
                return Step(self.frame(), 0.0, False, done, "timeout" if done else "ongoing")

        result = v.train("table", TableQ(), 11, SPEC, Failure, common.Budget(), NullRecorder())
        self.assertIsNone(result["first_success_episode"])
        self.assertEqual(result["success_count"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            recorder = v.Recorder(Path(tmp) / "trace.jsonl")
            try:
                with patch.object(v, "TRACE_LIMIT", 1), self.assertRaises(common.BudgetExceeded):
                    recorder.save({}, [], True)
            finally:
                recorder.close()
        with self.assertRaises(ValueError):
            v.external(v.ROOT / "trace.jsonl")

    def test_exact_bytes_and_cli_preflight(self):
        lock = v.verify_lock()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = root / "dev"
            dev.mkdir()
            dev_review = root / "dev-review.json"
            common.write_json(dev_review, review(lock, "dev"))
            dev_review_hash = common.sha(dev_review.read_bytes())
            binding = synthetic_dev(dev, lock, dev_review_hash)
            test_review = root / "test-review.json"
            common.write_json(test_review, review(lock, "test", binding))
            out = root / "test"
            argv = ["runner", "run", "--phase", "test", "--review", str(test_review),
                    "--dev-dir", str(dev), "--dev-review", str(dev_review), "--out", str(out)]
            originals = {name: (dev / name).read_bytes()
                         for name in ("receipt.json", "results.json", "trace.jsonl")}

            def rejected():
                with patch.object(sys, "argv", argv), patch.object(common, "check_runtime"), \
                     patch.object(common, "read_json", return_value=SPEC), \
                     patch.object(common, "make_env", side_effect=AssertionError("world made")) as factory:
                    with self.assertRaises(ValueError):
                        v.main()
                    factory.assert_not_called()
                self.assertFalse(out.exists())

            for name in originals:
                (dev / name).write_bytes(originals[name] + b" ")
                rejected()
                (dev / name).write_bytes(originals[name])

            # Coherent rewrites must also fail against the independently pinned review.
            (dev / "results.json").write_bytes(originals["results.json"] + b" ")
            raw = (dev / "results.json").read_bytes()
            common.write_json(dev / "receipt.json", v.receipt(
                "dev", lock, dev_review_hash, common.sha(raw), binding["trace_sha256"], True))
            rejected()
            for name, raw in originals.items():
                (dev / name).write_bytes(raw)
            trace = originals["trace.jsonl"] + b" "
            (dev / "trace.jsonl").write_bytes(trace)
            result = json.loads(originals["results.json"])
            result["trace"]["sha256"] = common.sha(trace)
            common.write_json(dev / "results.json", result)
            common.write_json(dev / "receipt.json", v.receipt(
                "dev", lock, dev_review_hash, common.sha((dev / "results.json").read_bytes()),
                common.sha(trace), True))
            rejected()
            for name, raw in originals.items():
                (dev / name).write_bytes(raw)
            common.write_json(test_review, review(lock, "dev"))
            rejected()
            common.write_json(test_review, review(lock, "test", {**binding, "trace_sha256": "0" * 64}))
            rejected()
            # The same entry point accepts a correctly bound review with a synthetic factory.
            common.write_json(test_review, review(lock, "test", binding))
            with patch.object(sys, "argv", argv), patch.object(common, "check_runtime"), \
                 patch.object(common, "read_json", return_value=SPEC), \
                 patch.object(common, "make_env", side_effect=SuccessFixture):
                with self.assertRaises(SystemExit) as exit_status:
                    v.main()
            self.assertIn(exit_status.exception.code, (0, 2))
            test_receipt = json.loads((out / "receipt.json").read_bytes())
            self.assertEqual(test_receipt["phase"], "test")
            self.assertEqual(test_receipt["dev_receipt_sha256"], binding["dev_receipt_sha256"])
            self.assertEqual(test_receipt["review_sha256"], common.sha(test_review.read_bytes()))
            self.assertEqual(test_receipt["results_sha256"], common.sha((out / "results.json").read_bytes()))
            self.assertEqual(test_receipt["trace_sha256"], common.sha((out / "trace.jsonl").read_bytes()))

    def test_dev_rejects_test_fields_and_previous_gate(self):
        lock = v.verify_lock()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            attestation = root / "review.json"
            common.write_json(attestation, {**review(lock, "dev"), "dev_receipt_sha256": None})
            out = root / "out"
            argv = ["runner", "run", "--phase", "dev", "--review", str(attestation), "--out", str(out)]
            with patch.object(sys, "argv", argv), patch.object(common, "make_env") as factory:
                with self.assertRaises(ValueError):
                    v.main()
                factory.assert_not_called()
            common.write_json(attestation, review(lock, "dev"))
            with patch.object(sys, "argv", argv + ["--dev-dir", str(root)]), \
                 patch.object(common, "check_runtime"), patch.object(common, "make_env") as factory:
                with self.assertRaises(SystemExit):
                    v.main()
                factory.assert_not_called()
            self.assertFalse(out.exists())

    def test_fixture_cli(self):
        output = subprocess.check_output([sys.executable, "-m", "experiments.minigrid_pilot_v3.runner",
                                          "fixture"], text=True, timeout=30)
        self.assertEqual(json.loads(output)["mode"], "synthetic_fixture")


if __name__ == "__main__":
    unittest.main()
