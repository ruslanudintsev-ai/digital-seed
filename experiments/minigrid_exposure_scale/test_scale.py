"""Synthetic fixtures only. Never instantiate Gymnasium or MiniGrid."""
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

    def reset(self, seed):
        self.n = 0
        self.seed = seed
        return np.full((56, 56, 3), seed % 251, dtype=np.uint8)

    def step(self, action):
        self.n += 1
        won = self.n >= 2 and action == 2
        timeout = self.n == self.horizon and not won
        image = np.full((56, 56, 3), (self.seed + self.n + action) % 251, dtype=np.uint8)
        return Transition(image, float(won), won, timeout,
                          "success" if won else "timeout" if timeout else "ongoing")

    def close(self):
        pass


def small_spec():
    spec = json.loads((runner.HERE / "spec.json").read_bytes())
    return {**spec, "checkpoints": [0, 4, 8, 16], "horizon": 4, "probe_episodes": 2}


class NoBudget:
    def check(self):
        pass


def fixture_worker(spec, out, through, seconds, channel, parent_pid):
    await_supervisor(channel, parent_pid)
    raise SystemExit(runner.execute(spec, out, through, seconds, Fixture))


class ScaleTests(unittest.TestCase):
    def test_seed_blocks(self):
        spec = json.loads((runner.HERE / "spec.json").read_bytes())
        old = {17001, *range(18001, 18004), *range(19001, 19005),
               *range(28001, 28004), *range(29001, 29005),
               3101, 3102, 3103, *range(4201, 4206), *range(7301, 7304),
               *range(8401, 8405), *range(9501, 9504), *range(10601, 10605)}
        blocks = []
        for slot, life in enumerate(spec["life_ids"]):
            self.assertNotIn(life, old)
            # Include all possible v1/v2 reset seeds, not just life IDs.
            a = engine.train_seed(spec, slot, 0)
            b = engine.train_seed(spec, slot, 1000000)
            blocks.append((a, b))
            for layout in engine.LAYOUTS:
                for i in range(spec["probe_episodes"]):
                    p = engine.probe_seed(spec, slot, layout, i)
                    blocks.append((p, p))
        for i, (a, b) in enumerate(blocks):
            self.assertTrue(0 <= a <= b < 2**32)
            self.assertTrue(all(b < c or d < a for c, d in blocks[i + 1:]))
        old_world = old | {life * 10000 + offset for life in old
                           for offset in (0, 5000, 6000)}
        self.assertTrue(all(not a <= seed <= b for a, b in blocks for seed in old_world))
        with self.assertRaises(ValueError):
            engine.train_seed(spec, 0, 1000001)

    def test_continuity_and_frozen_probe(self):
        spec = small_spec()
        for method in engine.METHODS:
            a = engine.Life(spec, 0, method, Fixture)
            b = engine.Life(spec, 0, method, Fixture)
            a.advance_to(3, NoBudget())
            before = a.snapshot()
            for layout in engine.LAYOUTS:
                result = engine.probe(a, layout, Fixture, NoBudget())
                self.assertEqual(result["episodes"], 2)
                self.assertEqual(sum(result["actions"]), result["completed_steps"])
            self.assertEqual(before, a.snapshot())
            a.advance_to(16, NoBudget())
            b.advance_to(16, NoBudget())
            self.assertEqual(a.snapshot(), b.snapshot())
            self.assertEqual(engine.digest(a.image), engine.digest(b.image))
            if a.policy:
                self.assertGreater(a.policy.updates, 0)
                self.assertGreater(np.linalg.norm(a.policy.weights), 0)
            a.close()
            b.close()

    def test_stage_and_stop(self):
        spec = small_spec()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(runner.execute(spec, out, 16, 60, Fixture), 0)
            data = json.loads((out / "stage-16.json").read_bytes())
            self.assertEqual(len(data["lives"]), 4)
            self.assertEqual(len(data["summary"]["fixed"]["paired_gain"]["bootstrap_95"]), 2)
            self.assertIn("gain_change_from_zero", data["summary"]["fixed"])
            for row in data["lives"]:
                for method in engine.METHODS:
                    self.assertEqual(sum(row[method]["training"]["actions"]), 16)
            self.assertFalse(list(out.glob("*.tmp")))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "STOP").touch()
            self.assertEqual(runner.execute(spec, out, 16, 60, Fixture), 2)
            self.assertEqual(json.loads((out / "status.json").read_bytes())["status"], "STOPPED")

    def test_saturation_requires_all_lives_and_layouts(self):
        spec = small_spec()
        def summary(rate, gain):
            return {layout: {"eligibility": {"per_life": [rate] * 4},
                             "paired_gain": {"bootstrap_95": [gain, gain]}}
                    for layout in engine.LAYOUTS}
        self.assertTrue(engine.saturated(summary(1, 1), summary(1, 1), spec))
        self.assertFalse(engine.saturated(summary(0.8, 1), summary(1, 1), spec))
        self.assertFalse(engine.saturated(summary(1, 1), summary(1, 0), spec))
        current = summary(1, 1)
        current["varied_start_same_layout"]["eligibility"]["per_life"][0] = 0.9
        self.assertFalse(engine.saturated(summary(1, 1), current, spec))

    def test_storage_limit_preserves_previous_stage(self):
        spec = small_spec()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            runner.publish_stage(out, 0, {"fixture": True}, spec)
            with self.assertRaises(BudgetExceeded):
                runner.publish_stage(out, 4, {"large": "x" * 100},
                                     {**spec, "output_limit_bytes": 65536})
            self.assertTrue((out / "stage-0.json").exists())
            self.assertFalse((out / "stage-4.json").exists())

    def test_review_and_lock_fail_closed(self):
        lock = runner.verify_lock()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.json"
            valid = {"reviewer": "POPPER", "decision": "AUTHORIZE_SCALE",
                     "lock_sha256": lock, "checks": runner.CHECKS, "evidence": "fixture"}
            path.write_bytes(runner.canonical(valid))
            self.assertEqual(runner.review_hash(path, lock), runner.sha(path.read_bytes()))
            for change in ({"decision": "PASS"}, {"lock_sha256": "0" * 64},
                           {"checks": []}, {"evidence": ""}):
                path.write_bytes(runner.canonical({**valid, **change}))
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

    def test_supervised_spawn_fixture(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "worker", fixture_worker):
            out = Path(tmp)
            self.assertEqual(runner.supervise(small_spec(), out, 16, 60), 0)
            self.assertTrue((out / "supervisor.json").exists())
            self.assertTrue((out / "stage-16.json").exists())


if __name__ == "__main__":
    unittest.main()
