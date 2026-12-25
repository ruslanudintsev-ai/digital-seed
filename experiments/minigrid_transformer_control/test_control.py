"""Synthetic-only tests. No Gym or MiniGrid world is instantiated."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.minigrid_exposure_scale.test_scale import Fixture, NoBudget
from experiments.minigrid_exposure_scale import engine as prior
from experiments.minigrid_eligibility_v2.runtime import await_supervisor
from . import engine, runner
from .model import Transformer, patches


def fixture_spec():
    return {**json.loads((runner.HERE / "spec.json").read_bytes()),
            "horizon": 4, "probe_episodes": 2}


def fixture_worker(spec, reference, out, through, seconds, checkpoints, channel, parent_pid):
    await_supervisor(channel, parent_pid)
    raise SystemExit(runner.execute(spec, reference, out, through, seconds, Fixture, checkpoints))


class ControlTests(unittest.TestCase):
    def test_pooling_and_attention_gradients(self):
        rng = np.random.default_rng(17)
        image = rng.integers(0, 256, (56, 56, 3), dtype=np.uint8)
        x = patches(image)[None]
        model = Transformer(19)
        p = model.forward(x)
        self.assertAlmostEqual(float(p.sum()), 1, places=6)
        self.assertEqual(x.shape, (1, 49, 3))
        g = model.gradients(x, np.array([2]), np.array([1.0]))
        for key in ("embed", "q", "k", "v", "o", "f1", "f2", "n1g", "n2b", "head"):
            a = model.p[key]
            index = tuple(0 for _ in a.shape)
            old = a[index]
            def loss():
                return -float(np.log(model.forward(x)[0, 2]))
            a[index] = old + 0.002
            plus = loss()
            a[index] = old - 0.002
            minus = loss()
            a[index] = old
            self.assertAlmostEqual(float(g[key][index]), (plus-minus)/0.004,
                                   delta=0.0015, msg=key)

    def test_continuity_and_frozen_probes(self):
        spec = fixture_spec()
        a, b = (engine.Life(spec, 0, Fixture) for _ in range(2))
        try:
            a.advance(3, NoBudget())
            before = a.snapshot()
            for layout in engine.LAYOUTS:
                p = prior.probe(a, layout, Fixture, NoBudget())
                self.assertEqual(p["episodes"], 2)
                self.assertEqual(sum(p["actions"]), p["completed_steps"])
            self.assertEqual(before, a.snapshot())
            a.advance(16, NoBudget())
            b.advance(16, NoBudget())
            self.assertEqual(a.snapshot(), b.snapshot())
            self.assertGreater(a.policy.updates, 0)
        finally:
            a.close()
            b.close()

    def test_reference_and_schedule(self):
        spec = fixture_spec()
        ref = json.loads((runner.HERE / "reference.json").read_bytes())
        self.assertEqual(ref["life_ids"], spec["life_ids"])
        for slot in range(4):
            self.assertEqual(prior.train_seed(spec, slot, 7),
                             1500000000 + slot*1000001 + 7)
            for layout in engine.LAYOUTS:
                self.assertEqual(prior.probe_seed(spec, slot, layout, 1),
                                 1510000000 + slot*1000 + engine.LAYOUTS.index(layout)*100 + 1)
        for target in spec["checkpoints"]:
            for method in ("eligibility", "random"):
                for layout in ("fixed", "varied"):
                    self.assertEqual(len(ref["stages"][str(target)][method][layout]["wins"]), 4)

    def test_gate_rejects_wrong_scope(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "review.json"
            path.write_text('{"reviewer":"POPPER","decision":"AUTHORIZE_SCALE"}')
            with self.assertRaises(ValueError):
                runner.review_hash(path, "wrong")
            path.write_text('{"reviewer":"POPPER","reviewer":"POPPER"}')
            with self.assertRaises(ValueError):
                runner.review_hash(path, "wrong")
        with self.assertRaises(ValueError):
            runner.external(runner.HERE / "output")

    def test_stage_and_budget_stop(self):
        spec = fixture_spec()
        ref = json.loads((runner.HERE / "reference.json").read_bytes())
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            code = runner.execute(spec, ref, out, 4096, 1, Fixture)
            self.assertEqual(code, 2)
            status = json.loads((out / "status.json").read_bytes())
            self.assertEqual(status["stages"]["4096"], "NOT_RUN")

        spec["checkpoints"] = [0]
        with tempfile.TemporaryDirectory() as d:
            code = runner.execute(spec, ref, Path(d), 0, 30, Fixture, True)
            self.assertEqual(code, 0)
            result = json.loads((Path(d) / "stage-0.json").read_bytes())
            self.assertEqual(len(result["lives"]), 4)
            self.assertTrue((Path(d) / "local-0-0.pkl").exists())

    def test_supervised_synthetic_worker(self):
        spec = {**fixture_spec(), "checkpoints": [0]}
        ref = json.loads((runner.HERE / "reference.json").read_bytes())
        with tempfile.TemporaryDirectory() as d:
            code = runner.supervise(spec, ref, Path(d), 0, 30, False, fixture_worker)
            self.assertEqual(code, 0)
            watch = json.loads((Path(d) / "supervisor.json").read_bytes())
            self.assertIsNone(watch["failure"])
            self.assertGreater(watch["peak_combined_rss_sample_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
