"""Synthetic fixtures plus an explicitly invoked Crafter engineering restart test."""
import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from .adapter import Crafter, Transition, world_pixels
from .policy import ACTIONS, DECAY, FEATURES, RATE, SHAPE, Policy, features
from .session import Session, probe
from .state import atomic_write, canonical, read_snapshot


class Fixture:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def reset(self):
        self.n = 0
        return np.full(SHAPE, self.rng.randrange(256), dtype=np.uint8)

    def step(self, action):
        self.n += 1
        image = np.full(SHAPE, self.rng.randrange(256), dtype=np.uint8)
        return Transition(image, 2.5 if self.n == 3 else -0.1, self.n == 5,
                          False, {"fixture": int(self.n >= 3)})


def engineering_factory(_):
    return Crafter(900000001)


def engineering(mode, path, real):
    factory = engineering_factory if real else Fixture
    path = Path(path)
    session = (Session.restore(read_snapshot(path / "split.json"), factory)
               if mode == "resume" else Session(0, "eligibility", factory))
    stop = (256 if mode == "split" else 513) if real else (64 if mode == "split" else 137)
    while session.stats["steps"] < stop:
        session.step()
    atomic_write(path / ("split.json" if mode == "split" else mode + ".json"), session.state())


def supervised_fixture(channel, parent_pid):
    from .runtime import await_supervisor
    await_supervisor(channel, parent_pid)
    session = Session(0, "random", Fixture)
    session.step()


def restart_fixture(real):
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("whole", "split", "resume"):
            args = [sys.executable, "-B", "-m", "experiments.crafter_e020.test_fixtures",
                    "engineering", mode, tmp]
            subprocess.run(args + (["real"] if real else []), check=True,
                           capture_output=True, text=True)
        return canonical(read_snapshot(Path(tmp) / "whole.json")) == canonical(
            read_snapshot(Path(tmp) / "resume.json"))


class Tests(unittest.TestCase):
    def test_hud_excluded_by_geometry(self):
        image = np.zeros(SHAPE, dtype=np.uint8)
        changed = image.copy()
        changed[49:, :, :] = 255
        changed[:, 63:, :] = 255
        np.testing.assert_array_equal(world_pixels(image), world_pixels(changed))
        changed[0, 0, :] = 255
        self.assertFalse(np.array_equal(world_pixels(image), world_pixels(changed)))

    def test_matches_bridge_arithmetic(self):
        from experiments.minigrid_seed_bridge import policy as bridge
        image = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(SHAPE)
        with patch.multiple(bridge, ACTIONS=ACTIONS, FEATURES=FEATURES, SHAPE=SHAPE,
                            MAX_EPISODE_STEPS=10000, features=features):
            original, port = bridge.PixelEligibilityPolicy(19), Policy(19)
            for i in range(40):
                a, b = original.act(image), port.act(image)
                self.assertEqual(a, b)
                end = i % 4 == 3
                for p, action in ((original, a), (port, b)):
                    p.observe(action, 0.25 if end else 0.0, image, end, False)
                np.testing.assert_array_equal(original.weights, port.weights)
                np.testing.assert_array_equal(original.trace, port.trace)
                self.assertEqual(original.baseline, port.baseline)
                self.assertEqual(original.rng.getstate(), port.rng.getstate())

    def test_runner_boundaries(self):
        from . import runner
        from .runtime import BudgetExceeded
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                from .state import local_root
                local_root(Path(__file__).parent)
            review = root / "review.json"
            review.write_text('{"reviewer":"ARGON"}')
            with self.assertRaises(ValueError):
                runner.verify_review(review, "0" * 64)
            class FixtureSession(Session):
                def __init__(self, slot, method, factory=Fixture):
                    super().__init__(slot, method, factory)
                @classmethod
                def restore(cls, data, factory=Fixture, check=lambda: None):
                    return super().restore(data, factory, check)
            def fixture_probe(session, count, check):
                return probe(session, count, check, Fixture)
            with patch.multiple(runner, POINTS=(0, 5, 12), PROBES=2,
                                Session=FixtureSession, probe=fixture_probe), \
                 patch.object(runner, "await_supervisor"), patch.object(runner, "low_priority"), \
                 patch.object(runner, "verify_lock", return_value="a" * 64), \
                 patch.object(runner, "check_versions"):
                runner.worker(root, "a" * 64, "b" * 64, 100, True, None, None)
                runner.worker(root, "a" * 64, "b" * 64, 100, False, None, None)
                rows = runner.summary(root)["lives"]
                self.assertEqual(len(rows), 6)
                for row in rows:
                    self.assertEqual(row["train"]["steps"], 12)
                    self.assertEqual(set(row["frozen_probes"]), {"0", "5", "12"})
                runner.session_path(root, 0, "random").unlink()
                with self.assertRaises(ValueError):
                    runner.worker(root, "a" * 64, "b" * 64, 100, False, None, None)

    def test_rule(self):
        image = np.zeros(SHAPE, dtype=np.uint8)
        self.assertEqual(features(image).shape, (FEATURES,))
        self.assertAlmostEqual(float(features(image) @ features(image)), 1)
        p = Policy(1)
        p.act(image)
        first = p._pending[1].copy()
        a = p._pending[0]
        p.observe(a, 0.0, image, False, False)
        a = p.act(image)
        second = p._pending[1].copy()
        p.observe(a, 2.5, image, True, False)
        np.testing.assert_allclose(p.weights, RATE * 2.5 * (DECAY * first + second))
        self.assertAlmostEqual(p.baseline, 0.125)
        self.assertFalse(p.trace.any())
        self.assertEqual(p.weights.shape, (ACTIONS, FEATURES))
        with self.assertRaises(ValueError):
            features(image.astype(float))

    def test_frozen_and_replay(self):
        session = Session(1, "eligibility", Fixture)
        for _ in range(7):
            session.step()
        before = canonical(session.state())
        probe(session, 2, lambda: None, Fixture)
        self.assertEqual(before, canonical(session.state()))
        restored = Session.restore(session.state(), Fixture)
        for _ in range(17):
            session.step()
            restored.step()
        self.assertEqual(canonical(session.state()), canonical(restored.state()))
        corrupt = dict(session.state(), digest="0" * 64)
        if corrupt["actions"]:
            with self.assertRaises(ValueError):
                Session.restore(corrupt, Fixture)

    def test_restart_processes(self):
        self.assertTrue(restart_fixture(False))

    def test_watchdog(self):
        from .runtime import supervise
        code, charge = supervise(supervised_fixture, (), limit=7200)
        self.assertEqual(code, 0)
        self.assertGreater(charge, 0)

    @unittest.skipUnless(os.environ.get("CRAFTER_ENGINEERING_RESTART") == "1",
                         "opt-in real Crafter engineering seed only")
    def test_real_restart(self):
        self.assertTrue(restart_fixture(True))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "engineering":
        engineering(sys.argv[2], sys.argv[3], len(sys.argv) > 4 and sys.argv[4] == "real")
    else:
        unittest.main()
