"""Synthetic fixtures only. No Gym or MiniGrid environments are instantiated."""
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import engine, runner
from experiments.minigrid_eligibility_v2.runtime import await_supervisor, BudgetExceeded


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
        self.layout = layout

    def reset(self, seed):
        self.seed, self.n = seed, 0
        return np.full((56, 56, 3), seed % 251, dtype=np.uint8)

    def step(self, action):
        self.n += 1
        won = self.n >= 3 and action == 2
        timeout = self.n == self.horizon and not won
        image = np.full((56, 56, 3), (self.seed + self.n + action) % 251, dtype=np.uint8)
        return Transition(image, float(won), won, timeout,
                          "success" if won else "timeout" if timeout else "ongoing")

    def close(self):
        pass


class NoBudget:
    def check(self):
        pass


def small_spec():
    spec = json.loads((runner.HERE / "spec.json").read_bytes())
    return {**spec, "checkpoints": [0, 4, 8, 16], "horizon": 5, "probe_episodes": 2}


def fixture_worker(spec, out, seconds, review_path, lock, review_digest, channel, parent_pid):
    await_supervisor(channel, parent_pid)
    raise SystemExit(runner.execute(spec, out, seconds, Fixture))


class TransferTests(unittest.TestCase):
    def test_seed_blocks(self):
        spec = json.loads((runner.HERE / "spec.json").read_bytes())
        blocks = []
        for slot in range(4):
            for phase in range(2):
                blocks.append((engine.train_seed(spec, slot, phase, 0),
                               engine.train_seed(spec, slot, phase, 100000)))
            for layout in (*engine.EMPTY_LAYOUTS, engine.DOOR):
                a = engine.probe_seed(spec, slot, layout, 0)
                blocks.append((a, engine.probe_seed(spec, slot, layout, 31)))
        for i, (a, b) in enumerate(blocks):
            self.assertTrue(0 <= a <= b < 2**32)
            self.assertTrue(all(b < c or d < a for c, d in blocks[i + 1:]))
            # Previous scale and eligibility schedules, including derived reset seeds.
            old = [(1500000000, 1504000003), (1510000000, 1510003199)]
            ids = [17001, *range(18001, 18004), *range(19001, 19005),
                   *range(28001, 28004), *range(29001, 29005)]
            self.assertTrue(all(b < c or d < a for c, d in old))
            self.assertTrue(all(not a <= life * 10000 + offset + j <= b
                                for life in ids for offset in (0, 5000, 6000)
                                for j in range(4097)))
        with self.assertRaises(ValueError):
            engine.train_seed(spec, 0, 0, spec["train_stride"])

    def test_continuity_and_frozen_probes(self):
        spec = small_spec()
        a = engine.Life(spec, 0, "experienced", Fixture)
        b = engine.Life(spec, 0, "experienced", Fixture)
        for life in (a, b):
            life.begin(0)
        a.advance_to(4, NoBudget())
        before = a.snapshot()
        for layout in (*engine.EMPTY_LAYOUTS, engine.DOOR):
            probe = engine.probe(a, layout, Fixture, NoBudget())
            self.assertEqual(sum(probe["actions"]), probe["completed_steps"])
        self.assertEqual(before, a.snapshot())
        a.advance_to(16, NoBudget())
        b.advance_to(16, NoBudget())
        self.assertEqual(a.snapshot(), b.snapshot())
        self.assertIsNone(a.image)
        policy = a.policy
        updates = policy.updates
        a.begin(1)
        b.begin(1)
        self.assertIs(a.policy, policy)
        self.assertEqual(a.policy.updates, updates)
        self.assertTrue(np.any(a.policy.weights))
        a.advance_to(16, NoBudget())
        b.advance_to(16, NoBudget())
        self.assertEqual(a.snapshot(), b.snapshot())
        self.assertIsNone(a.image)
        a.close()
        b.close()

    def test_phase_boundary_preserves_reward_and_updates(self):
        class NeverWins(Fixture):
            def step(self, action):
                self.n += 1
                return Transition(np.zeros((56, 56, 3), dtype=np.uint8),
                                  0.25, False, False, "ongoing")
        life = engine.Life(small_spec(), 0, "experienced", NeverWins)
        life.begin(0)
        life.advance_to(4, NoBudget())
        with self.assertRaises(ValueError):
            life.begin(1)
        life.advance_to(16, NoBudget())
        self.assertEqual(life.stats["reward"], 4.0)
        self.assertEqual(life.policy.updates, 1)
        life.begin(1)
        self.assertEqual(life.policy.updates, 1)
        life.close()

    def test_full_fixture_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(runner.execute(small_spec(), out, 60, Fixture), 0)
            status = json.loads((out / "status.json").read_bytes())
            self.assertEqual(status["status"], "COMPLETE")
            result = json.loads((out / "stage-return-0.json").read_bytes())
            self.assertEqual(len(result["transfer_auc"]["per_life"]), 4)
            self.assertIn("fixed", result["retention_after_minus_before"])
            door = json.loads((out / "stage-door-16.json").read_bytes())
            for row in door["lives"]:
                for method in ("experienced", "novice", "random"):
                    self.assertEqual(sum(row[method]["training"]["actions"]), 16)
            self.assertFalse(list(out.glob("*.tmp")))

    def test_stop_and_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "STOP").touch()
            self.assertEqual(runner.execute(small_spec(), out, 60, Fixture), 2)
            self.assertEqual(json.loads((out / "status.json").read_bytes())["status"], "STOPPED")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(BudgetExceeded):
                runner.publish_stage(Path(tmp), "x", {}, {"output_limit_bytes": 65536})

    def test_review_and_lock(self):
        lock = runner.verify_lock()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.json"
            evidence = Path(tmp) / "evidence.md"
            evidence.write_text("synthetic review fixture " + lock)
            valid = {"reviewer": "POPPER", "decision": "AUTHORIZE_TRANSFER",
                     "lock_sha256": lock, "checks": runner.CHECKS,
                     "evidence": {"path": "evidence.md", "sha256": runner.sha(evidence.read_bytes())}}
            path.write_bytes(runner.canonical(valid))
            self.assertEqual(runner.review_hash(path, lock), runner.sha(path.read_bytes()))
            for change in ({"decision": "PASS"}, {"lock_sha256": "0" * 64},
                           {"checks": []}, {"evidence": ""}):
                path.write_bytes(runner.canonical({**valid, **change}))
                with self.assertRaises(ValueError):
                    runner.review_hash(path, lock)
            path.write_bytes(runner.canonical(valid))
            evidence.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                runner.review_hash(path, lock)
            path.write_text('{"reviewer":"POPPER","reviewer":"POPPER"}')
            with self.assertRaises(ValueError):
                runner.review_hash(path, lock)
        with self.assertRaises(ValueError):
            runner.external(runner.ROOT / "output")
        with patch.object(runner, "lock_contents", return_value={}):
            with self.assertRaises(ValueError):
                runner.verify_lock()

    def test_supervised_spawn(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "worker", fixture_worker):
            out = Path(tmp)
            self.assertEqual(runner.supervise(small_spec(), out, 60), 0)
            self.assertTrue((out / "supervisor.json").exists())
            self.assertTrue((out / "stage-return-0.json").exists())

    def test_watchdog_memory_stop(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "worker", fixture_worker):
            out = Path(tmp)
            spec = {**small_spec(), "rss_limit_bytes": 1}
            self.assertEqual(runner.supervise(spec, out, 60), 2)
            self.assertEqual(json.loads((out / "supervisor.json").read_bytes())["failure"],
                             "supervisor resource limit")

    def test_worker_rejects_missing_authorization(self):
        with patch.object(runner, "await_supervisor") as handshake:
            with self.assertRaises((TypeError, ValueError, OSError)):
                runner.worker(small_spec(), Path("."), 60, None, None, None, None, 0)
            handshake.assert_not_called()


if __name__ == "__main__":
    unittest.main()
