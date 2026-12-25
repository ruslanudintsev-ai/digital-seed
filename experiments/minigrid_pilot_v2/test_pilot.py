import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

from experiments.minigrid_pilot.fixture import Fixture, Step
from experiments.minigrid_pilot.learners import TableQ, encode, state_hash
from experiments.minigrid_pilot import runner as common
from . import runner as v
from .viewer import render


SPEC = {"horizon": 4, "checkpoints": [0, 4, 16], "probe_episodes": 2,
        "epsilon_start": 1.0, "epsilon_end": 0.1, "epsilon_decay_steps": 12}


class SuccessFixture(Fixture):
    def step(self, action):
        self.t += 1
        done = self.t == 2
        return Step(self.frame(), float(done), done, False, "success" if done else "ongoing")


class OwnActionTests(unittest.TestCase):
    def test_recording_and_schedule(self):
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
                selected = [t for t in traces if t["identity"]["kind"] == "training"
                            and t["identity"]["method"] == method]
                reasons = [s for t in selected for s in t["identity"]["selection"]]
                self.assertCountEqual(reasons, ["first", "middle", "final", "first_success"])
            for trace in traces:
                for step in trace["steps"]:
                    self.assertEqual(len(zlib.decompress(base64.b64decode(step["observation"]))),
                                     56 * 56 * 3)
            html = Path(tmp) / "view.html"
            render(path, html)
            self.assertIn("data:image/png;base64,", html.read_text(encoding="utf-8"))
            self.assertEqual(v.epsilon(0, SPEC), 1)
            self.assertAlmostEqual(v.epsilon(100, SPEC), 0.1)

    def test_failure_and_frozen_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = v.Recorder(Path(tmp) / "trace.jsonl")
            try:
                agent = TableQ()
                obs = Fixture("empty", 4).reset(1)
                agent.update(encode(obs), 0, 1.0, encode(obs), True)
                before = state_hash(agent)
                v.probe(agent, Fixture, "empty", 11, 2, 4, common.Budget(), recorder, "table", 0)
                self.assertEqual(before, state_hash(agent))
                class Failure(Fixture):
                    def step(self, action):
                        self.t += 1
                        done = self.t == self.horizon
                        return Step(self.frame(), 0.0, False, done, "timeout" if done else "ongoing")
                result = v.train("table", TableQ(), 11, SPEC, Failure, common.Budget(), recorder)
                self.assertIsNone(result["first_success_episode"])
                self.assertEqual(result["success_count"], 0)
            finally:
                recorder.close()

    def test_boundaries_and_cli(self):
        with self.assertRaises(ValueError):
            v.external(v.ROOT / "trace.jsonl")
        v.verify_lock()
        output = subprocess.check_output([sys.executable, "-m",
                                          "experiments.minigrid_pilot_v2.runner", "fixture"],
                                         text=True, timeout=30)
        self.assertEqual(json.loads(output)["mode"], "synthetic_fixture")
        with tempfile.TemporaryDirectory() as tmp:
            review = Path(tmp) / "review.json"
            review.write_text('{"reviewer":"POPPER","decision":"PASS","lock_sha256":"wrong"}')
            out = Path(tmp) / "out"
            run = subprocess.run([sys.executable, "-m", "experiments.minigrid_pilot_v2.runner",
                                  "run", "--phase", "dev", "--review", str(review), "--out", str(out)],
                                 capture_output=True, timeout=30)
            self.assertNotEqual(run.returncode, 0)
            self.assertFalse(out.exists())

    def test_policy_uses_learned_values(self):
        import random
        agent = TableQ()
        obs = Fixture("empty", 4).reset(1)
        x = encode(obs)
        agent.update(x, 3, 1.0, x, True)
        self.assertEqual(v.choose(agent, obs, random.Random(7), 0), (3, "greedy"))
        self.assertEqual(v.choose(agent, obs, random.Random(7), 1)[1], "explore")

    def test_trace_limit_and_dev_receipt_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = v.Recorder(root / "trace.jsonl")
            try:
                with patch.object(v, "TRACE_LIMIT", 1):
                    with self.assertRaises(common.BudgetExceeded):
                        rec.save({"kind": "fixture"}, [], True)
                self.assertEqual(rec.size, 0)
                life = v.life_run(11, SPEC, SuccessFixture, common.Budget(), rec)
                trace_hash = rec.receipt()["sha256"]
            finally:
                rec.close()
            final = str(SPEC["checkpoints"][-1])
            for row in life["methods"]["random"][final]["empty"]["episodes"]:
                row["success"] = False
            result = {"phase": "dev", "status": "COMPLETE", "lock_sha256": "lock",
                      "lives": [life], "summary": v.summarize([life], SPEC),
                      "resources": {"cpu_seconds": 1, "wall_seconds": 1, "peak_rss_bytes": 100},
                      "trace": {"sha256": trace_hash}}
            spec = {**SPEC, "dev_seeds": [11]}
            common.write_json(root / "results.json", result)
            raw = (root / "results.json").read_bytes()
            common.write_json(root / "receipt.json",
                              v.receipt("dev", "lock", "review", common.sha(raw), trace_hash, True))
            v.verify_dev(root, "lock", "review", spec)
            with (root / "trace.jsonl").open("ab") as stream:
                stream.write(b"tampered")
            with self.assertRaises(ValueError):
                v.verify_dev(root, "lock", "review", spec)


if __name__ == "__main__":
    unittest.main()
