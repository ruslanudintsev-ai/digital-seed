"""Synthetic fixtures only. No MiniGrid or Gymnasium worlds are constructed."""
import contextlib
from dataclasses import dataclass
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import engine, metrics, runner, scope
from .runtime import Budget, BudgetExceeded, await_supervisor, process_usage, supervise

SPEC = {"dev_seeds": [18001], "test_seeds": [19001], "horizon": 4,
        "checkpoints": [0, 4, 16], "probe_episodes": 2,
        "epsilon_start": 1.0, "epsilon_end": 0.1, "epsilon_decay_steps": 12}


@dataclass
class Transition:
    observation: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    outcome: str

    @property
    def done(self):
        return self.terminated or self.truncated


class Fixture:
    def __init__(self, layout, horizon):
        self.horizon = horizon

    def reset(self, seed):
        self.step_count = 0
        self.image = np.full((56, 56, 3), seed % 251, dtype=np.uint8)
        return self.image.copy()

    def step(self, action):
        self.step_count += 1
        self.image = self.image.copy()
        self.image[0, 0, 0] = (self.step_count + action) % 256
        success = self.step_count >= 2 and action == 2
        timeout = self.step_count == self.horizon and not success
        return Transition(self.image.copy(), float(success), success, timeout,
                          "success" if success else "timeout" if timeout else "ongoing")

    def close(self):
        pass


def fixture_run():
    lives = [engine.life_run(18001, SPEC, Fixture, Budget())]
    metrics.validate(lives, SPEC["dev_seeds"], SPEC)
    return {"mode": "synthetic_fixture", "primary_criterion": metrics.summarize(
        lives, SPEC)["primary_criterion"], "trace_sha256": scope.sha(runner.trace_bytes(lives))}


def review(lock, phase, binding=None):
    return {"reviewer": "POPPER", "decision": "AUTHORIZE_" + phase.upper(),
            "lock_sha256": lock, "phase": phase, "checks": scope.CHECKS[phase],
            "evidence": "synthetic test attestation", **(binding or {})}


def supervised_fixture(channel, parent_pid):
    await_supervisor(channel, parent_pid)
    fixture_run()


def supervised_wait(marker, channel, parent_pid):
    await_supervisor(channel, parent_pid)
    import time
    marker.write_text("started")
    time.sleep(30)


class ExperimentTests(unittest.TestCase):
    def test_worker_cli_rejected_before_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rev = root / "review.json"
            rev.write_bytes(runner.canonical(review(runner.verify_lock(), "dev")))
            out = root / "out"
            arguments = ["_worker", "--phase", "dev", "--review", str(rev), "--out", str(out)]
            # Exercise the real module CLI with an absent review so even a
            # regression cannot start a real world.
            result = subprocess.run([sys.executable, "-B", "-m",
                "experiments.minigrid_eligibility_v2.runner", *arguments[:-3],
                str(root / "missing.json"), "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid choice", result.stderr)
            with patch.object(sys, "argv", ["runner", *arguments]), \
                 patch.object(runner, "preflight") as preflight, \
                 patch.object(runner, "_run_worker") as worker, \
                 patch.object(engine, "make_env") as factory, \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    runner.main()
                self.assertEqual(exc.exception.code, 2)
                preflight.assert_not_called()
                worker.assert_not_called()
                factory.assert_not_called()
            self.assertFalse(out.exists())

    def test_spawn_handshake_and_external_limit(self):
        with self.assertRaises(ValueError):
            await_supervisor(None, -1)
        self.assertEqual(supervise(supervised_fixture, ()), 0)
        import argparse
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = argparse.Namespace(phase="dev", review=root / "missing.json",
                                      out=root / "out", dev_dir=None, dev_review=None)
            self.assertEqual(supervise(runner._spawn_worker, (args,)), 1)
            self.assertFalse(args.out.exists())
        import time
        with tempfile.TemporaryDirectory() as tmp, \
             patch("experiments.minigrid_eligibility_v2.runtime.START", time.monotonic()), \
             patch("experiments.minigrid_eligibility_v2.runtime.WALL_LIMIT", 4.0):
            marker = Path(tmp) / "started"
            with self.assertRaises(BudgetExceeded):
                supervise(supervised_wait, (marker,))
            self.assertTrue(marker.exists())

    def test_source_and_registration(self):
        self.assertEqual(len(runner.verify_lock()), 64)
        spec = runner.read_spec()
        self.assertTrue(set(spec["dev_seeds"]).isdisjoint(spec["test_seeds"]))
        pilot = {3101, 3102, 3103, *range(4201, 4206), *range(7301, 7304),
                 *range(8401, 8405), *range(9501, 9504), *range(10601, 10605)}
        self.assertTrue(pilot.isdisjoint(spec["dev_seeds"] + spec["test_seeds"]))
        excluded = {17001, *range(18001, 18004), *range(19001, 19005)}
        self.assertTrue(excluded.isdisjoint(spec["dev_seeds"] + spec["test_seeds"]))
        # All train and probe seeds occupy disjoint life blocks.
        blocks = [set(range(life * 10000, life * 10000 + 6000 + 8))
                  for life in spec["dev_seeds"] + spec["test_seeds"]]
        self.assertEqual(sum(map(len, blocks)), len(set().union(*blocks)))
        with patch.object(runner, "lock_contents", return_value={}):
            with self.assertRaises(ValueError):
                runner.verify_lock()

    def test_continuity_and_equal_actions(self):
        instances = []
        original = engine.PixelEligibilityPolicy

        def tracked(seed):
            policy = original(seed)
            instances.append(policy)
            return policy

        with patch.object(engine, "PixelEligibilityPolicy", tracked):
            life = engine.life_run(18001, SPEC, Fixture, Budget())
        metrics.validate([life], SPEC["dev_seeds"], SPEC)
        self.assertEqual(len(instances), 1)
        self.assertGreater(instances[0].episodes, 1)
        self.assertTrue(np.any(instances[0].weights))
        for method in engine.METHODS:
            data = life["methods"][method]
            self.assertEqual(sum(e["steps"] for e in data["episodes"]), 16)
            self.assertEqual(data["own_actions"], 16)
        self.assertEqual(life["methods"]["table"]["checkpoints"]["16"]["updates"], 32)
        self.assertLess(life["methods"]["eligibility"]["checkpoints"]["16"]["updates"], 16)
        before = engine.state_hash(instances[0])
        engine.probe("eligibility", instances[0], 18001, "fixed", SPEC, Fixture, Budget())
        self.assertEqual(engine.state_hash(instances[0]), before)

    def test_metrics_reject_inconsistent_actions_and_updates(self):
        life = engine.life_run(18001, SPEC, Fixture, Budget())
        life["methods"]["table"]["checkpoints"]["16"]["updates"] -= 1
        with self.assertRaises(ValueError):
            metrics.validate([life], SPEC["dev_seeds"], SPEC)
        life = engine.life_run(18001, SPEC, Fixture, Budget())
        life["methods"]["random"]["episodes"][0]["actions"][0] += 1
        with self.assertRaises(ValueError):
            metrics.validate([life], SPEC["dev_seeds"], SPEC)

    def test_weights_survive_environment_resets(self):
        policy_type = engine.PixelEligibilityPolicy
        observe, act = policy_type.observe, policy_type.act
        saved = {}
        continuations = []

        def track_observe(policy, *args):
            result = observe(policy, *args)
            if args[3] or args[4]:
                saved[id(policy)] = policy.weights.copy()
            return result

        def track_act(policy, image):
            if policy.episode_steps == 0 and id(policy) in saved:
                np.testing.assert_array_equal(policy.weights, saved[id(policy)])
                continuations.append(bool(np.any(policy.weights)))
            return act(policy, image)

        with patch.object(policy_type, "observe", track_observe), \
             patch.object(policy_type, "act", track_act):
            engine.train("eligibility", 18001, SPEC, Fixture, Budget())
        self.assertTrue(any(continuations))

    def test_scope_is_explicit_and_phase_specific(self):
        lock = runner.verify_lock()
        valid = review(lock, "dev")
        scope.verify_scope(valid, lock, "dev")
        for invalid in ({**valid, "decision": "PASS"}, {**valid, "phase": "test"},
                        {**valid, "checks": []}, {**valid, "extra": True},
                        {**valid, "evidence": " "}, {**valid, "lock_sha256": "0" * 64},
                        {"evidence": "anything"}):
            with self.assertRaises(ValueError):
                scope.verify_scope(invalid, lock, "dev")
        with self.assertRaises(ValueError):
            scope.verify_scope(review(lock, "test"), lock, "test")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.json"
            path.write_text('{"reviewer":"POPPER","reviewer":"POPPER"}')
            with self.assertRaises(ValueError):
                scope.load_review(path, lock, "dev")

    def test_bound_bytes_and_preflight_before_world(self):
        lock = runner.verify_lock()
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(runner, "read_spec", return_value=SPEC), \
             patch.object(runner, "check_runtime"):
            root = Path(tmp)
            dev_review = root / "dev-review.json"
            dev_review.write_bytes(runner.canonical(review(lock, "dev")))
            dev = root / "dev"
            args = ["runner", "run", "--phase", "dev", "--review", str(dev_review),
                    "--out", str(dev)]
            with patch.object(sys, "argv", args), patch.object(runner, "supervise") as supervisor:
                runner.preflight(type("Args", (), {"phase": "dev", "review": dev_review,
                    "out": dev, "dev_dir": None, "dev_review": None})())
                supervisor.assert_not_called()
            import argparse
            dev_args = argparse.Namespace(phase="dev", review=dev_review, out=dev,
                                          dev_dir=None, dev_review=None)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner._run_worker(dev_args, Fixture), 0)
            binding = runner.verify_dev(dev, lock, scope.sha(dev_review.read_bytes()), SPEC)
            test_review = root / "test-review.json"
            test_review.write_bytes(runner.canonical(review(lock, "test", binding)))
            out = root / "test"
            test_args = argparse.Namespace(phase="test", review=test_review, out=out,
                                           dev_dir=dev, dev_review=dev_review)
            runner.preflight(test_args)
            originals = {n: (dev / n).read_bytes()
                         for n in ("receipt.json", "results.json", "trace.jsonl")}

            def rejected():
                with patch.object(engine, "make_env") as factory:
                    with self.assertRaises(ValueError):
                        runner._run_worker(test_args, factory)
                    factory.assert_not_called()
                self.assertFalse(out.exists())

            for name, raw in originals.items():
                (dev / name).write_bytes(raw + b" ")
                rejected()
                (dev / name).write_bytes(raw)

            # Even a coherent rewrite with freshly computed receipts cannot
            # replace the independently reviewed exact bytes.
            raw = originals["results.json"] + b" "
            (dev / "results.json").write_bytes(raw)
            updated = runner.receipt("dev", lock, scope.sha(dev_review.read_bytes()),
                                     scope.sha(raw), binding["trace_sha256"], "FEASIBLE")
            (dev / "receipt.json").write_bytes(runner.canonical(updated) + b"\n")
            rejected()
            for name, raw in originals.items():
                (dev / name).write_bytes(raw)

            data = json.loads(originals["results.json"])
            data["lives"][0]["methods"]["eligibility"]["trace_sha256"] = "a" * 64
            trace = runner.trace_bytes(data["lives"])
            data["trace_sha256"] = scope.sha(trace)
            raw = runner.canonical(data) + b"\n"
            (dev / "results.json").write_bytes(raw)
            (dev / "trace.jsonl").write_bytes(trace)
            updated = runner.receipt("dev", lock, scope.sha(dev_review.read_bytes()),
                                     scope.sha(raw), scope.sha(trace), "FEASIBLE")
            (dev / "receipt.json").write_bytes(runner.canonical(updated) + b"\n")
            rejected()
            for name, raw in originals.items():
                (dev / name).write_bytes(raw)
            test_review.write_bytes(runner.canonical(review(lock, "dev")))
            rejected()
            test_review.write_bytes(runner.canonical(review(lock, "test", binding)))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIn(runner._run_worker(test_args, Fixture), (0, 2))
            receipt = json.loads((out / "receipt.json").read_bytes())
            self.assertEqual(receipt["dev_receipt_sha256"], binding["dev_receipt_sha256"])

    def test_dev_rejects_prior_gate_and_local_output(self):
        import argparse
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rev = root / "review.json"
            rev.write_bytes(runner.canonical(review(runner.verify_lock(), "dev")))
            args = argparse.Namespace(phase="dev", review=rev, out=root / "out",
                                      dev_dir=root, dev_review=None)
            with patch.object(engine, "make_env") as factory:
                with self.assertRaises(ValueError):
                    runner._run_worker(args, factory)
                factory.assert_not_called()
            self.assertFalse(args.out.exists())
        with self.assertRaises(ValueError):
            runner.external(runner.ROOT / "out")

    def test_resource_accounting_and_fixture(self):
        cpu, peak = process_usage()
        self.assertGreaterEqual(cpu, 0)
        self.assertGreater(peak, 0)
        self.assertEqual(fixture_run()["mode"], "synthetic_fixture")


if __name__ == "__main__":
    unittest.main()
