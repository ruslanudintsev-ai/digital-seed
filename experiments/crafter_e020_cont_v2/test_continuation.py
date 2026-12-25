"""Synthetic controls only. No registered world or scientific training."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.crafter_e020.session import Session, probe
from experiments.crafter_e020.state import atomic_write, canonical, read_snapshot
from experiments.crafter_e020.test_fixtures import Fixture
from .monitor import RSS_LIMIT, monitor
from .runner import authorize, chunk_worker, one_probe
from experiments.crafter_e020.runtime import await_supervisor
from . import runner


def slow_worker(channel, parent_pid):
    await_supervisor(channel, parent_pid)
    time.sleep(10)


class ContinuationTests(unittest.TestCase):
    def test_resource_lock_and_original_anchors(self):
        lock, _ = runner.verify()
        prior, digest = runner.v1.verify()
        self.assertEqual(digest, lock["continuation_v1_lock"])
        self.assertEqual(lock["anchors"], prior["anchors"])
        self.assertEqual(lock["original_charge"], prior["original_charge"])
        self.assertAlmostEqual(lock["original_charge"], 2378.594)
        self.assertEqual(lock["original_rss_limit_bytes"], 512 * 1024**2)
        self.assertEqual(lock["rss_limit_bytes"], 5 * 1024**3)
        self.assertEqual(RSS_LIMIT, lock["rss_limit_bytes"])
        self.assertEqual(lock["cumulative_limit_seconds"], 7200)

    def test_combined_rss_cap_stops_worker(self):
        # Exercise the real monitor with a deterministic over-cap sample.
        import importlib
        mod = importlib.import_module("experiments.crafter_e020_cont_v2.monitor")
        usage = mod.process_usage

        def over_cap(process=None):
            cpu, peak = usage(process)
            return cpu, peak + (RSS_LIMIT if process is not None else 0)

        with patch.object(mod, "process_usage", side_effect=over_cap):
            result = monitor(slow_worker, (), 30)
        self.assertEqual(result["reason"], "rss_limit", result)
        self.assertGreater(result["sample"]["peak_combined_bytes"], RSS_LIMIT)
        self.assertIsNotNone(result["exitcode"])

    def test_fresh_process_resume_matches_whole(self):
        lock = {"original_lock": "a" * 64, "original_review": "b" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method in ("eligibility", "random"):
                key = (0, method)
                whole = Session(*key, factory=Fixture)
                initial = {"lock": lock["original_lock"], "review": lock["original_review"],
                           "session": whole.state()}
                source = root / "initial.json"
                atomic_write(source, initial)
                for _ in range(23):
                    whole.step()
                for n in (8, 15):
                    output = root / ("out-" + str(n) + ".json")
                    result = monitor(chunk_worker, (source, key, "train", n, [],
                                                    output, lock, Fixture), 30)
                    self.assertEqual(result["reason"], "ok", result)
                    candidate = read_snapshot(output)
                    source = root / "next.json"
                    atomic_write(source, candidate["life"])
                self.assertEqual(canonical(read_snapshot(source)["session"]),
                                 canonical(whole.state()))

    def test_probe_matches_registered_evaluator(self):
        for method in ("eligibility", "random"):
            session = Session(1, method, Fixture)
            before = canonical(session.state())
            expected = probe(session, 4, lambda: None, Fixture)
            actual = [one_probe(session, i, lambda: None, Fixture) for i in range(4)]
            self.assertEqual(canonical(actual), canonical(expected))
            self.assertEqual(canonical(session.state()), before)

    def test_watchdog_records_stop(self):
        result = monitor(slow_worker, (), 0.5)
        self.assertEqual(result["reason"], "time_limit")
        self.assertIn("peak_combined_bytes", result["sample"])
        self.assertIn("wall_seconds", result)

    def test_review_is_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.json"
            path.write_text('{"reviewer":"ARGON"}')
            with self.assertRaises(ValueError):
                authorize(path, "a" * 64, {"original_review": "b" * 64})
            import json
            review = {"reviewer": "ARGON", "decision": "AUTHORIZE_CONTINUATION",
                      "lock_sha256": "a" * 64, "original_review": "b" * 64,
                      "evidence": "synthetic fixture"}
            path.write_text(json.dumps(review))
            with self.assertRaises(ValueError):
                authorize(path, "a" * 64, {"original_review": "b" * 64})
            review["reviewer"] = "POPPER"
            path.write_text(json.dumps(review))
            self.assertEqual(len(authorize(path, "a" * 64, {"original_review": "b" * 64})), 64)
            with self.assertRaises(ValueError):
                authorize(path, "c" * 64, {"original_review": "b" * 64})

    def test_ledger_and_resume_after_stop(self):
        lock = {"original_lock": "a" * 64, "original_review": "b" * 64,
                "original_charge": 2378.594, "anchors": {}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial = root / "initial"
            for key in runner.KEYS:
                session = Session(*key, factory=Fixture)
                name = f"life-{key[0]}-{key[1]}.json"
                atomic_write(initial / name, {"lock": lock["original_lock"],
                             "review": lock["original_review"], "session": session.state()})
            atomic_write(initial / "manifest.json", {"lock": lock["original_lock"],
                         "review": lock["original_review"]})
            atomic_write(initial / "budget.json", {"charged_seconds": lock["original_charge"]})
            lock["anchors"] = {n: runner.file_sha(initial / n) for n in runner.NAMES}
            atomic_write(root / "head.json", {
                "lock": "c" * 64, "review": None, "partial": {},
                "lives": {f"{i}-{m}": lock["anchors"][f"life-{i}-{m}.json"]
                          for i, m in runner.KEYS}})
            atomic_write(root / "budget.json", {"charged_seconds": lock["original_charge"],
                         "pending": None, "events": []})
            calls = []

            def fake_monitor(target, args, seconds):
                calls.append(1)
                if len(calls) == 2:
                    return {"reason": "rss_limit", "sample": {"peak_combined_bytes": 5 * 1024**3 + 1}}
                target(*args[:-1], Fixture, None, None)
                return {"reason": "ok", "sample": {"worker_cpu_seconds": 1},
                        "wall_seconds": 1, "supervisor_cpu_seconds": 0}

            with patch.object(runner, "verify", return_value=(lock, "c" * 64)), \
                 patch.object(runner.old, "check_versions"), \
                 patch.object(runner, "authorize", return_value="d" * 64), \
                 patch.object(runner.old, "POINTS", (0, 5)), \
                 patch.object(runner, "CHUNK", 3), \
                 patch.object(runner, "monitor", fake_monitor), \
                 patch.object(runner, "await_supervisor"), \
                 patch.object(runner.old, "low_priority"):
                self.assertEqual(runner.run(root, "unused"), 75)
                stopped = read_snapshot(root / "budget.json")
                self.assertEqual(stopped["events"][-1]["monitor"]["reason"], "rss_limit")
                self.assertGreater(stopped["charged_seconds"], lock["original_charge"])
                self.assertEqual(runner.run(root, "unused"), 0)
            final = read_snapshot(root / "budget.json")
            self.assertGreater(final["charged_seconds"], stopped["charged_seconds"])
            head = read_snapshot(root / "head.json")
            for key in runner.KEYS:
                state = read_snapshot(runner.object_path(root, head, key, lock))["session"]
                self.assertEqual(state["stats"]["steps"], 5)
                self.assertEqual(set(state["probes"]), {"0", "5"})


if __name__ == "__main__":
    unittest.main()
