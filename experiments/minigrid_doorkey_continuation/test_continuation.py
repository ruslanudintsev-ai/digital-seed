"""Synthetic engineering checks. No registered scientific actions are executed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from experiments.minigrid_doorkey_transfer_v2 import runner as v2, storage as old_storage
from experiments.minigrid_doorkey_transfer_v2 import test_resume as fixture
from experiments.minigrid_doorkey_transfer_v2.state import Transfer
from experiments.minigrid_eligibility_v2.runtime import await_supervisor
from experiments.minigrid_life_checkpoint.codec import canonical, parse, sha
from digital_seed.lifelong import writer_lock
from . import runner, storage


def archive(parent):
    source = storage.directory(parent / "source", create=True)
    r = Transfer(fixture.fixture())
    try:
        fixture.until(r, "transition")
        old_storage.save(r, source / "state", fixture.LOCK, fixture.RUNTIME)
        r.tick()
        old_storage.save(r, source / "state", fixture.LOCK, fixture.RUNTIME)
        v2.export(r, source / "results", r.spec)
        v2.write(source / "budget.json", {"identity": {"lock": fixture.LOCK},
                 "cpu_charged": 7200, "wall_charged": 7200, "session": None})
        v2.write(source / "supervisor.json", {"failure": "fixture"})
        pins = {"source_checkpoint_sha256": sha(storage.read(source / "state/checkpoint.json")),
                "source_previous_sha256": sha(storage.read(source / "state/checkpoint.previous.json")),
                "source_budget_sha256": sha(storage.read(source / "budget.json")),
                "source_supervisor_sha256": sha(storage.read(source / "supervisor.json")),
                "source_lock_sha256": fixture.LOCK,
                "source_runtime_sha256": sha(canonical(fixture.RUNTIME)),
                "original_cpu_wall_charge_seconds": 7200,
                "source_cursor": {k: r.state()[k] for k in
                                  ("task", "mode", "layout", "budget_used", "evaluation_steps")},
                "source_stage_sha256": {p.name: sha(storage.read(p))
                                        for p in (source / "results").iterdir()}}
        v2.write(source / "fixture-pins.json", pins)
        return source, pins
    finally:
        r.close()


def fixture_worker(root, source, lock, review_path, review_digest, session, seconds,
                   remaining, resume, channel, parent_pid):
    with writer_lock(storage.directory(root / "worker-lease")):
        await_supervisor(channel, parent_pid)
        if review_digest == "crash" or review_path == "crash":
            if not resume:
                pins = parse(storage.read(source / "fixture-pins.json"))
                runner.execute(fixture.fixture(), root, source, pins, fixture.LOCK, lock,
                               fixture.RUNTIME, v2.old.factory, resume=False, seconds=seconds,
                               remaining=remaining, pause_at=lambda r: True)
            os._exit(3)
        pins = parse(storage.read(source / "fixture-pins.json"))
        status = runner.execute(fixture.fixture(), root, source, pins, fixture.LOCK, lock,
                                fixture.RUNTIME, v2.old.factory, resume=resume, seconds=seconds,
                                remaining=remaining, pause_at=None if resume else
                                lambda r: fixture.point(r, "probe"))
        v2.write(root / "worker-final.json", {"session": session, "status": status,
                 "cpu_seconds": runner.time.process_time()})
        raise SystemExit(0 if status == "COMPLETE" else 2)


def child(source, out):
    pins = parse(storage.read(source / "fixture-pins.json"))
    raw = storage.verify_archive(source, pins, fixture.fixture(), fixture.LOCK, fixture.RUNTIME)
    r = storage.restore(raw, fixture.fixture(), fixture.LOCK, fixture.RUNTIME, v2.old.factory)
    try:
        return fixture.finish(r)
    finally:
        r.close()


class ContinuationTests(unittest.TestCase):
    def test_fresh_process_replay_and_source_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            source, pins = archive(parent)
            raw = storage.verify_archive(source, pins, fixture.fixture(), fixture.LOCK, fixture.RUNTIME)
            r = storage.restore(raw, fixture.fixture(), fixture.LOCK, fixture.RUNTIME, v2.old.factory)
            try:
                expected = fixture.finish(r)
            finally:
                r.close()
            result = subprocess.run([sys.executable, "-B", "-m", __name__, str(source)],
                                    capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), expected)
            self.assertEqual(storage.verify_archive(source, pins, fixture.fixture(),
                                                   fixture.LOCK, fixture.RUNTIME), raw)
            pins["source_checkpoint_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "archive hash"):
                storage.verify_archive(source, pins, fixture.fixture(), fixture.LOCK, fixture.RUNTIME)

    def test_supervised_pause_resume_and_charge(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            source, pins = archive(parent)
            out = parent / "source-continuation"
            args = (out, source, "e" * 64, None, "fixture", 120)
            self.assertEqual(runner.supervise(*args, False, limit=240, _worker=fixture_worker), 2)
            first = parse(storage.read(out / "budget.json"))
            self.assertEqual(runner.supervise(*args, True, limit=240, _worker=fixture_worker), 0)
            second = parse(storage.read(out / "budget.json"))
            self.assertGreater(second["cpu_charged"], first["cpu_charged"])
            self.assertGreater(second["wall_charged"], first["wall_charged"])
            self.assertTrue((out / "results/stage-return-0.json").exists())
            self.assertEqual(sha(storage.read(source / "state/checkpoint.json")),
                             pins["source_checkpoint_sha256"])
            with self.assertRaisesRegex(ValueError, "exhausted"):
                runner.supervise(*args, True, limit=1, _worker=fixture_worker)

    def test_crash_reservation_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            source, _ = archive(parent)
            out = parent / "source-continuation"
            args = (out, source, "e" * 64, None)
            self.assertEqual(runner.supervise(*args, "crash", 10, False, limit=20,
                                              _worker=fixture_worker), 3)
            ledger = parse(storage.read(out / "budget.json"))
            self.assertEqual((ledger["cpu_charged"], ledger["wall_charged"]), (10, 10))
            ledger["session"] = "lost-supervisor"
            v2.write(out / "budget.json", ledger)
            self.assertEqual(runner.supervise(*args, "crash", 10, True, limit=20,
                                              _worker=fixture_worker), 3)
            ledger = parse(storage.read(out / "budget.json"))
            self.assertEqual((ledger["cpu_charged"], ledger["wall_charged"]), (20, 20))
            with self.assertRaisesRegex(ValueError, "exhausted"):
                runner.supervise(*args, "crash", 10, True, limit=20, _worker=fixture_worker)

    def test_watchdog_keeps_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            source, _ = archive(parent)
            out = parent / "source-continuation"
            self.assertEqual(runner.supervise(out, source, "e" * 64, None, "fixture", 30,
                                              False, limit=60, rss=1, _worker=fixture_worker), 2)
            ledger = parse(storage.read(out / "budget.json"))
            self.assertEqual((ledger["cpu_charged"], ledger["wall_charged"]), (30, 30))
            self.assertEqual(parse(storage.read(out / "supervisor.json"))["failure"],
                             "supervisor resource limit")
            with self.assertRaisesRegex(ValueError, "checkpoint missing"):
                runner.supervise(out, source, "e" * 64, None, "fixture", 30, True,
                                 limit=60, _worker=fixture_worker)

    def test_recover_saved_cursor_after_worker_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            source, pins = archive(parent)
            out = parent / "source-continuation"
            args = (out, source, "e" * 64)
            self.assertEqual(runner.supervise(*args, "crash", "fixture", 30, False, limit=120,
                                              _worker=fixture_worker), 3)
            self.assertTrue((out / "state/checkpoint.json").exists())
            # The fixture worker accepts the same digest on resume and completes.
            self.assertEqual(runner.supervise(*args, "crash", "fixture", 60, True, limit=120,
                                              _worker=fixture_worker), 3)
            self.assertEqual(runner.supervise(*args, None, "fixture", 60, True, limit=120,
                                              _worker=fixture_worker), 0)
            self.assertEqual(sha(storage.read(source / "state/checkpoint.json")),
                             pins["source_checkpoint_sha256"])

    def test_disjoint_and_review_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                runner.separate(p, p / "nested")
            review = storage.directory(p / "private", create=True) / "review.json"
            v2.write(review, {"reviewer": "POPPER", "decision": "AUTHORIZE_CONTINUATION",
                     "lock_sha256": "wrong", "checks": runner.CHECKS,
                     "evidence": {"path": "evidence.txt", "sha256": "0" * 64}})
            with self.assertRaisesRegex(ValueError, "authorization"):
                runner.review_hash(review, "e" * 64)


if __name__ == "__main__":
    print(canonical(child(Path(sys.argv[1]), None)).decode())
