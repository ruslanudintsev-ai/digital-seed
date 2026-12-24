import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / 'experiments/DS-E015-B/run.py'
spec = importlib.util.spec_from_file_location('e015b', path)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


class SelectiveRecallTests(unittest.TestCase):
    def test_reference_and_mask(self):
        patterns, near, other = B.worlds(B.DEV[0])
        self.assertEqual(len({tuple(p) for p in patterns + near + other}), 72)
        model = B.A.Correlation()
        for p in patterns[:12]:
            model.learn(p)
        mask = [i < 32 for i in range(B.D)]
        values = patterns[0].copy()
        altered = [v if mask[i] else 1-v for i, v in enumerate(values)]
        for gated in (False, True):
            a = B.matrix_prediction(model, values, mask, 12, gated)
            self.assertEqual(a, B.matrix_prediction(model, altered, mask, 12, gated))
        self.assertEqual(model.recall(values, mask), B.matrix_prediction(model, values, mask, 12, False)[0])
        for gated in (False, True):
            self.assertEqual(B.nn_prediction(patterns[:12], values, mask, gated),
                             B.nn_prediction(patterns[:12], altered, mask, gated))
        self.assertEqual(B.nn_prediction(patterns[:12], values, mask, False)[0],
                         B.nn_prediction(patterns[:12], values, mask, True)[0])

    def test_thresholds_and_auc(self):
        rows = [(c, g, s, e) for c in B.COUNTS for g, s, e in
                [('known', 2., True), ('known', 1., True), ('near', 1., False),
                 ('unrelated', 0., False)]]
        self.assertEqual(B.calibrate(rows), {str(c): 2. for c in B.COUNTS})
        self.assertIsNone(B.apply_gate({1}, 2., None))
        self.assertEqual(B.apply_gate({1}, 2., 2.), {1})
        self.assertEqual(B.auc([1, None], [1, 0]), .375)

    def test_sequential_memory_and_empty(self):
        patterns, _, _ = B.worlds(B.DEV[0])
        w = B.Willshaw()
        for p in patterns[:12]:
            w.learn(p)
        old = [row.copy() for row in w.w]
        for p in patterns[12:]:
            w.learn(p)
        self.assertTrue(all(w.w[i][j] >= old[i][j] for i in range(B.D) for j in range(B.D)))
        self.assertIsNone(w.recall([0]*B.D, [False]*B.D))
        self.assertIsNone(B.nn_prediction(patterns, [0]*B.D, [False]*B.D, True)[0])


if __name__ == '__main__':
    unittest.main()
