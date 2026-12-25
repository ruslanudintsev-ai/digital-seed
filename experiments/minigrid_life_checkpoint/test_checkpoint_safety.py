"""Synthetic regression tests for checkpoint ownership and accounting."""
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from . import storage
from .codec import canonical, parse, sha
from .runner_state import Runner, validate_spec
from .test_checkpoint import finish, fixture_spec, tick


def restart_spec():
    spec = fixture_spec()
    spec["targets"] = [7, 45]
    return spec


def trace(runner, count):
    result = []
    actions = 0
    for _ in range(500):
        event = tick(runner)
        if event is None:
            raise AssertionError("fixture ended before trace boundary")
        result.append([sha(canonical(event)), sha(canonical(runner.state()))])
        actions += int(len(event) == 6)
        if actions == count:
            return result
    raise AssertionError("trace exceeded bound")


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "state"
        self.runner = Runner(fixture_spec())
        self.addCleanup(self.runner.close)

    def test_stale_writer_and_new_runner_cannot_replace(self):
        storage.save(self.runner, self.directory)
        stale = storage.load(self.directory)
        self.addCleanup(stale.close)
        tick(self.runner)
        storage.save(self.runner, self.directory)
        files = {p.name: p.read_bytes() for p in self.directory.iterdir() if p.name != ".writer-lock"}
        fresh = Runner(fixture_spec())
        self.addCleanup(fresh.close)
        for writer in (stale, fresh):
            with self.assertRaisesRegex(ValueError, "stale checkpoint writer"):
                storage.save(writer, self.directory)
            self.assertEqual(files, {p.name: p.read_bytes() for p in self.directory.iterdir()
                                     if p.name != ".writer-lock"})
        restored = storage.load(self.directory)
        self.addCleanup(restored.close)
        self.assertEqual(restored.state(), self.runner.state())

    def test_missing_current_and_previous_recovery(self):
        storage.save(self.runner, self.directory)
        tick(self.runner)
        storage.save(self.runner, self.directory)
        recovered = storage.load(self.directory, previous=True)
        self.addCleanup(recovered.close)
        with self.assertRaisesRegex(ValueError, "stale checkpoint writer"):
            storage.save(recovered, self.directory)
        storage.save(recovered, Path(self.temp.name) / "recovered")
        (self.directory / "checkpoint.json").unlink()
        with self.assertRaisesRegex(ValueError, "checkpoint disappeared"):
            storage.save(self.runner, self.directory)

    def test_worst_case_budget_and_replay_bound(self):
        spec = fixture_spec()
        required = len(spec["lives"]) * (spec["targets"][-1] + len(spec["targets"])
                                           * sum(p["horizon"] for p in spec["probes"]))
        spec["budget"] = required
        validate_spec(spec)
        spec["budget"] -= 1
        with self.assertRaisesRegex(ValueError, "worst-case"):
            validate_spec(spec)
        spec = fixture_spec()
        spec["lives"] = [dict(spec["lives"][0], id=str(i), horizon=1000) for i in range(8)]
        spec["probes"] = [{"environment": "doorkey", "horizon": 192}]
        spec["budget"] = 100000
        validate_spec(spec)
        spec["probes"][0]["horizon"] += 1
        with self.assertRaisesRegex(ValueError, "replay budget"):
            validate_spec(spec)

    def test_exact_completed_and_active_probe_accounting(self):
        for _ in range(100):
            tick(self.runner)
            if self.runner.probe_steps and self.runner.evaluation is not None and self.runner.evaluation.steps:
                break
        else:
            self.fail("no completed and active probes")
        state = self.runner.state()
        self.assertEqual(state["cursor"]["evaluation_steps"], sum(state["probe_steps"])
                         + len(state["evaluation"]["journal"]["actions"]))
        for delta in (-1, 1):
            bad = copy.deepcopy(state)
            bad["cursor"]["evaluation_steps"] += delta
            bad["budget_used"] += delta
            with self.assertRaisesRegex(ValueError, "evaluation accounting"):
                Runner.restore(bad, fixture_spec())
        bad = copy.deepcopy(state)
        bad["probe_steps"].pop()
        with self.assertRaisesRegex(ValueError, "probe receipts"):
            Runner.restore(bad, fixture_spec())

    def test_restart_69_ticks_in_new_process(self):
        runner = Runner(restart_spec())
        self.addCleanup(runner.close)
        for _ in range(6):
            tick(runner)
        self.assertEqual(runner.lives[0].env.phase, "active")
        storage.save(runner, self.directory)
        child = subprocess.run([sys.executable, "-B", "-m",
                                "experiments.minigrid_life_checkpoint.test_checkpoint_safety",
                                "--worker", str(self.directory)], capture_output=True, text=True,
                               timeout=90)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(parse(child.stdout), trace(runner, 69))

    def test_restart_before_commit(self):
        for _ in range(200):
            if self.runner.cursor["phase"] == "commit":
                break
            tick(self.runner)
        else:
            self.fail("commit boundary not reached")
        storage.save(self.runner, self.directory)
        restored = storage.load(self.directory, fixture_spec())
        self.addCleanup(restored.close)
        self.assertEqual(restored.state(), self.runner.state())
        self.assertEqual(finish(restored), finish(self.runner))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        runner = storage.load(sys.argv[2], restart_spec())
        try:
            print(canonical(trace(runner, 69)).decode())
        finally:
            runner.close()
    else:
        unittest.main()
