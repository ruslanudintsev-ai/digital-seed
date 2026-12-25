import copy
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from .fixture import Fixture, Step
from .learners import LinearQ, TableQ, encode, greedy, replay, state_hash
from .runner import (Budget, canonical, make_env, probe, receipt_payload, run_life,
                     sha, summarize, trace_step, validate_lives, verify_dev,
                     verify_review, write_json)


class PilotTests(unittest.TestCase):
    def test_encoder_and_causal_updates(self):
        a = np.full((56, 56, 3), 16, dtype=np.uint8)
        b = a.copy()
        b[0:8, 0:8] = 255
        x, y = encode(a), encode(b)
        self.assertNotEqual(x[0], y[0])
        self.assertEqual(x[1].shape, (147,))
        self.assertGreater(float(y[1].sum()), float(x[1].sum()))
        with self.assertRaises(ValueError):
            encode(a.astype(float))
        for agent in (TableQ(), LinearQ()):
            self.assertEqual(max(agent.values(x)), 0)
            pending = [(x, 1, 0.0, y, False), (y, 2, 1.0, x, True)]
            for transition in pending:
                agent.update(*transition)
            replay([agent], pending)
            self.assertEqual(pending, [])
            self.assertEqual(agent.updates, 4)
            self.assertGreater(agent.values(x)[1], 0)
            self.assertGreater(agent.values(y)[2], 0)

    def test_trace_is_order_and_consequence_sensitive(self):
        obs = np.zeros((56, 56, 3), dtype=np.uint8)
        nxt = np.ones_like(obs)
        def trace(action, reward, end):
            h = hashlib.sha256()
            trace_step(h, obs, action, Step(nxt, reward, end, False, "ongoing"))
            return h.hexdigest()
        self.assertEqual(len({trace(0, 0, False), trace(1, 0, False),
                              trace(0, 1, False), trace(0, 0, True)}), 4)

    def test_frozen_probe_and_unknown_state_do_not_mutate(self):
        for agent in (TableQ(), LinearQ()):
            x = encode(np.zeros((56, 56, 3), dtype=np.uint8))
            agent.update(x, 0, 1.0, x, True)
            before = state_hash(agent)
            probe(agent, Fixture, "empty", 11, 2, 4, Budget())
            self.assertEqual(before, state_hash(agent))
            frozen = copy.deepcopy(agent)
            greedy(frozen.values(x), random.Random(3))
            self.assertEqual(before, state_hash(frozen))

    def test_life_continues_across_resets_and_budget_is_equal(self):
        spec = {"horizon": 4, "checkpoints": [0, 4, 16], "probe_episodes": 2}
        record = {}
        run_life(11, spec, Fixture, Budget(), record)
        validate_lives([record], spec, [11])
        for name in ("table", "linear"):
            self.assertEqual(record["checkpoints"]["16"]["agents"][name]["updates"], 32)
        again = {}
        run_life(11, spec, Fixture, Budget(), again)
        for row in (record, again):
            del row["method_cost"]
            for checkpoint in row["checkpoints"].values():
                del checkpoint["cost_to_checkpoint"]
        self.assertEqual(record, again)

    def test_adapter_random_start_smoke_only(self):
        env = make_env("random_empty", 4)
        try:
            a = env.reset(7)
            b = env.reset(7)
            np.testing.assert_array_equal(a, b)
            for _ in range(4):
                tr = env.step(0)
                if tr.done:
                    break
            self.assertTrue(tr.done)
        finally:
            env.close()

    def test_phase_reviews_are_exact_and_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.json"
            write_json(path, {"reviewer": "POPPER", "decision": "PASS",
                              "lock_sha256": "abc", "phases": ["dev"], "evidence": "fixture"})
            self.assertEqual(verify_review(path, "abc", "dev"), sha(path.read_bytes()))
            for lock, phase in (("other", "dev"), ("abc", "test")):
                with self.assertRaises(ValueError):
                    verify_review(path, lock, phase)

    def test_dev_gate_binds_exact_results_and_receipt(self):
        spec = {"dev_seeds": [11], "horizon": 4, "checkpoints": [0, 4, 16],
                "probe_episodes": 2}
        life = {}
        run_life(11, spec, Fixture, Budget(), life)
        # Synthetic gate fixture with deliberately separated success rates.
        for env in ("empty", "random_empty"):
            for episode in life["checkpoints"]["0"]["probes"]["fresh_random"][env]["episodes"]:
                episode["success"] = False
            for episode in life["checkpoints"]["16"]["probes"]["table"][env]["episodes"]:
                episode["success"] = True
        result = {"phase": "dev", "status": "COMPLETE", "lock_sha256": "lock",
                  "lives": [life], "summary": summarize([life], spec),
                  "resources": {"cpu_seconds": 1, "wall_seconds": 1, "peak_rss_bytes": 100}}
        self.assertTrue(result["summary"]["criterion"])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_json(directory / "results.json", result)
            receipt = receipt_payload("dev", "lock", "review",
                                      sha((directory / "results.json").read_bytes()), True)
            write_json(directory / "receipt.json", receipt)
            self.assertEqual(verify_dev(directory, "lock", "review", spec),
                             sha((directory / "receipt.json").read_bytes()))
            with self.assertRaises(ValueError):
                verify_dev(directory, "lock", "other-review", spec)
            (directory / "results.json").write_bytes(canonical(result) + b"  ")
            with self.assertRaises(ValueError):
                verify_dev(directory, "lock", "review", spec)

    def test_fixture_cli(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "experiments.minigrid_pilot.runner", "fixture"],
            text=True, timeout=30)
        result = json.loads(output)
        self.assertEqual(result["mode"], "synthetic_fixture")
        self.assertEqual(result["final_agents"]["table"]["updates"], 32)


if __name__ == "__main__":
    unittest.main()
