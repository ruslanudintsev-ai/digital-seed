"""Unit checks and input-only preflight; never runs registered outcome evaluation."""
import hashlib
import importlib.util
import json
import random
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e024", HERE / "experiment.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


class PilotTests(unittest.TestCase):
    def test_code_lock(self):
        data = (HERE / "experiment.py").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "e84e46e73341b6b8ee1c9c54fd206b8edaf1274fc8ef79433152210d1a1a92f0")

    def test_input_only_identifiability(self):
        for seed in e.SEEDS:
            held, train = e.design(seed)
            self.assertTrue(set(held).isdisjoint(train))
            rng = random.Random(seed + 2000000)
            keys = {rng.choice(train) | (rng.randrange(4) << 4) for _ in range(256)}
            signatures = {tuple(e.value(k, p, f) for k in sorted(keys)) for p, f in e.candidates()}
            self.assertEqual(len(signatures), len(e.PAIRS) * len(e.FUNCTIONS))

    def test_dev_world_and_batch(self):
        held, parents, funcs, truth, stream, fixed = e.world(e.DEV)
        self.assertTrue(all(k & 15 not in held for k, _ in stream))
        self.assertEqual(len(e.FUNCTIONS), 10)
        model = e.Tables(e.PAIRS)
        for k, bits in stream[:32]:
            model.update(k, bits[0])
        batch = e.batch_model(stream[:32], 0)
        self.assertEqual(model.counts, batch.counts)
        for a, b in zip(model.weights(), batch.batch()):
            self.assertAlmostEqual(a, b, places=11)
        state = e.packed(model)
        score = e.evaluate(lambda j, k: model.predict(k), held, truth)
        self.assertEqual(state, e.packed(model))
        self.assertTrue(0 <= score["brier"] <= 1)

    def test_saved_results(self):
        path = HERE / "results.json"
        if not path.exists():
            self.skipTest("Main run not yet recorded")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "COMPLETE")
        for kind in ("structured", "unstructured"):
            worlds = data[kind]
            self.assertEqual([w["seed"] for w in worlds], list(e.SEEDS))
            self.assertEqual(e.summarize(worlds), data["summary"][kind])
            for w in worlds:
                self.assertEqual(set(w["snapshots"]), {str(t) for t in e.CHECKS})
                for snap in w["snapshots"].values():
                    self.assertLessEqual(snap["batch_weight_max_error"], 1e-9)
        self.assertEqual(e.decision(data["summary"]["structured"]), data["decision"])


if __name__ == "__main__":
    unittest.main()
