import importlib.util
import json
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("recall_e015", Path(__file__).resolve().parents[1] / "experiments/DS-E015-A/run.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class RecallTests(unittest.TestCase):
    def test_resume_and_mask(self):
        p = [int(i < mod.K) for i in range(mod.D)]
        model = mod.Correlation()
        model.learn(p)
        restored = mod.Correlation(json.loads(json.dumps(model.weights)))
        q = [int(i < 3) for i in range(mod.D)]
        mask = [i < 3 or i >= 12 for i in range(mod.D)]
        self.assertEqual(model.recall(q, mask), restored.recall(q, mask))
        self.assertEqual(model.recall(q, mask), {3, 4, 5})
        q[8] = 1
        self.assertEqual(model.recall(q, mask), restored.recall(q, mask))
        second = [int(20 <= i < 20 + mod.K) for i in range(mod.D)]
        model.learn(second)
        restored.learn(second)
        self.assertEqual(model.weights, restored.weights)

    def test_empty_and_exact(self):
        p = [int(i < mod.K) for i in range(mod.D)]
        self.assertIsNone(mod.Correlation().recall([0]*mod.D, [False]*mod.D))
        mask = [i < 3 for i in range(mod.D)]
        self.assertEqual(mod.search([p], p, mask, True), {3, 4, 5})
        self.assertIsNone(mod.search([p, p], p, mask, True))

    def test_determinism(self):
        self.assertEqual(mod.run(81000), mod.run(81000))


if __name__ == "__main__":
    unittest.main()
