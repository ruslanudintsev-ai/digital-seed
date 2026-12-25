"""Engineering-only process restart tests. No registered science seeds."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import runner, storage
from .state import Transfer
from experiments.minigrid_life_checkpoint.codec import canonical, sha
from experiments.minigrid_doorkey_transfer.test_transfer import Fixture, NoBudget

LOCK = "e" * 64
RUNTIME = {"fixture": True}


def fixture():
    return {"schema": 2, "life_ids": [4000000101], "train_seed_base": 4000001000,
            "train_stride": 20, "probe_seed_base": 4000010000, "probe_stride": 1000,
            "checkpoints": [0, 4, 9], "horizon": 7, "probe_episodes": 2,
            "bootstrap_seed": 4000000102, "bootstrap_samples": 2000,
            "cpu_wall_limit_seconds": 7200, "rss_limit_bytes": 536870912,
            "output_limit_bytes": 16777216}


def point(r, kind):
    if r.complete:
        return False
    i, slot, method = r.tasks[r.task]
    phase, target = r.schedule[i]
    life = r.lives[slot, method]
    if kind == "training":
        return phase == "empty" and life.env is not None and life.env.steps == 2
    if kind == "transition":
        return phase == "door" and life.phase == 1 and life.env is not None and life.env.steps == 2
    return r.mode == "probe" and r.probe_env is not None and r.probe_env.steps == 1


def until(r, kind):
    for _ in range(10000):
        if point(r, kind):
            return
        if r.complete:
            break
        r.tick()
    raise AssertionError("fixture checkpoint not reached: " + kind)


def finish(r):
    events = []
    while not r.complete:
        events.append(r.tick())
    return {"future": sha(canonical(events)), "state": sha(canonical(r.state())),
            "budget": r.budget_used, "stages": [s["sha256"] for s in r.stages]}


def child(path):
    r = storage.load(path, fixture(), LOCK, RUNTIME, runner.old.factory)
    try:
        print(canonical(finish(r)).decode())
    finally:
        r.close()


def fixture_worker(root, spec, lock, review_path, review_digest, session, seconds, remaining,
                   resume, channel, parent_pid):
    runner.await_supervisor(channel, parent_pid)
    status = runner.execute(spec, root, lock, RUNTIME, resume=resume,
                            session_seconds=seconds, remaining=remaining,
                            pause_at=None if resume else lambda r: point(r, "transition"))
    runner.write(root / "worker-final.json", {"session": session, "status": status,
                 "error": None, "cpu_seconds": runner.time.process_time(), "energy": "NOT_MEASURED"})
    raise SystemExit(0 if status == "COMPLETE" else 2)


class ResumeTests(unittest.TestCase):
    def test_process_restart_at_training_transition_and_probe(self):
        for kind in ("training", "transition", "probe"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "state"
                r = Transfer(fixture())
                try:
                    until(r, kind)
                    storage.save(r, path, LOCK, RUNTIME)
                    expected = finish(r)
                    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                               MKL_NUM_THREADS="1")
                    result = subprocess.run([sys.executable, "-B", "-m", __name__, str(path)],
                                            capture_output=True, text=True, env=env, timeout=120)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads(result.stdout), expected)
                finally:
                    r.close()

    def test_corruption_identity_and_stale_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            r = Transfer(fixture())
            until(r, "training")
            storage.save(r, path, LOCK, RUNTIME)
            stale = storage.load(path, fixture(), LOCK, RUNTIME, runner.old.factory)
            try:
                r.tick()
                storage.save(r, path, LOCK, RUNTIME)
                with self.assertRaisesRegex(ValueError, "stale"):
                    storage.save(stale, path, LOCK, RUNTIME)
                with self.assertRaisesRegex(ValueError, "identity"):
                    storage.load(path, fixture(), "x" * 64, RUNTIME, runner.old.factory)
                target = path / "checkpoint.json"
                raw = target.read_bytes()
                obj = json.loads(raw)
                obj["state"]["budget_used"] += 1
                target.write_bytes(canonical(obj))
                with self.assertRaisesRegex(ValueError, "checksum"):
                    storage.load(path, fixture(), LOCK, RUNTIME, runner.old.factory)
                obj["sha256"] = sha(canonical({k: v for k, v in obj.items() if k != "sha256"}))
                target.write_bytes(canonical(obj))
                with self.assertRaisesRegex(ValueError, "budget"):
                    storage.load(path, fixture(), LOCK, RUNTIME, runner.old.factory)
                previous = storage.load(path, fixture(), LOCK, RUNTIME, runner.old.factory, previous=True)
                try:
                    with self.assertRaisesRegex(ValueError, "stale"):
                        storage.save(previous, path, LOCK, RUNTIME)
                finally:
                    previous.close()
            finally:
                stale.close()
                r.close()

    def test_atomic_failure_keeps_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            r = Transfer(fixture())
            try:
                until(r, "training")
                storage.save(r, path, LOCK, RUNTIME)
                raw = (path / "checkpoint.json").read_bytes()
                r.tick()
                with patch.object(storage, "atomic_write", side_effect=OSError("fixture failure")):
                    with self.assertRaises(OSError):
                        storage.save(r, path, LOCK, RUNTIME)
                self.assertEqual((path / "checkpoint.json").read_bytes(), raw)
            finally:
                r.close()

    def test_supervised_pause_resume_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            args = (path, fixture(), LOCK, None, "r" * 64, 120)
            self.assertEqual(runner.supervise(*args, False, _worker=fixture_worker), 2)
            first = json.loads((path / "budget.json").read_bytes())
            self.assertGreater(first["wall_charged"], 0)
            self.assertEqual(runner.supervise(*args, True, _worker=fixture_worker), 0)
            second = json.loads((path / "budget.json").read_bytes())
            self.assertGreater(second["wall_charged"], first["wall_charged"])
            self.assertGreater(second["cpu_charged"], first["cpu_charged"])
            self.assertEqual(json.loads((path / "worker-final.json").read_bytes())["status"], "COMPLETE")

    def test_pause_resume_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = storage.directory(Path(tmp) / "run", create=True)
            status = runner.execute(fixture(), root, LOCK, RUNTIME,
                                    pause_at=lambda r: point(r, "transition"))
            self.assertEqual(status, "PAUSED")
            self.assertEqual(runner.execute(fixture(), root, LOCK, RUNTIME, resume=True), "COMPLETE")
            result = json.loads((root / "results" / "stage-return-0.json").read_bytes())
            self.assertIn("transfer_auc", result)
            self.assertIn("retention_after_minus_before", result)
            self.assertNotIn("weights", json.dumps(result))
            r = storage.load(root / "state", fixture(), LOCK, RUNTIME, runner.old.factory)
            try:
                self.assertTrue(r.complete)
            finally:
                r.close()

    def test_seed_blocks(self):
        spec = json.loads((runner.HERE / "spec.json").read_bytes())
        blocks = [(runner.old.train_seed(spec, s, p, 0),
                   runner.old.train_seed(spec, s, p, 100000))
                  for s in range(4) for p in range(2)]
        blocks += [(runner.old.probe_seed(spec, s, layout, 0),
                    runner.old.probe_seed(spec, s, layout, 31))
                   for s in range(4) for layout in (*runner.old.EMPTY_LAYOUTS, runner.old.DOOR)]
        prior = json.loads((runner.old_runner.HERE / "spec.json").read_bytes())
        old_blocks = [(runner.old.train_seed(prior, s, p, 0),
                       runner.old.train_seed(prior, s, p, 100000))
                      for s in range(4) for p in range(2)]
        old_blocks += [(prior["probe_seed_base"], prior["probe_seed_base"] + 3999)]
        for i, (a, b) in enumerate(blocks):
            self.assertTrue(0 <= a <= b < 2**32)
            self.assertTrue(all(b < c or d < a for c, d in blocks[i + 1:] + old_blocks))
        self.assertEqual(runner.verify_lock(), sha((runner.HERE / "lock.json").read_bytes()))

    def test_scientific_metrics_match_v1_on_fixture(self):
        spec = fixture()
        r = Transfer(spec, Fixture)
        groups = [{m: runner.old.Life(spec, 0, m, Fixture)
                   for m in ("experienced", "novice", "random")}]
        for m in ("experienced", "random"):
            groups[0][m].begin(0)
        try:
            while not r.complete:
                r.tick()
            index = 0
            for phase in ("empty", "door", "return"):
                if phase == "door":
                    for m in ("experienced", "novice", "random"):
                        groups[0][m].begin(1)
                for target in (spec["checkpoints"] if phase != "return" else [0]):
                    expected = runner.old.stage(groups, phase, target, spec, Fixture, NoBudget())
                    actual = r.stages[index]["payload"]
                    self.assertEqual(actual["summary"], expected["summary"])
                    for a, b in zip(actual["lives"], expected["lives"]):
                        for method in a.keys() - {"life_id"}:
                            for key in ("phase_actions", "training", "partial_episode_steps", "updates", "probes"):
                                self.assertEqual(a[method][key], b[method][key], (phase, target, method, key))
                    index += 1
        finally:
            r.close()
            for group in groups:
                for life in group.values():
                    life.close()


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] != "-v":
        child(Path(sys.argv[1]))
    else:
        unittest.main()
