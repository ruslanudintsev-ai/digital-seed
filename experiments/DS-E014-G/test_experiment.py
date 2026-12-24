"""Development-only structural and evaluator tests."""
import unittest

import experiment as e


class ExperimentTests(unittest.TestCase):
    def test_factor_balance_and_permutation(self):
        for regime in e.REGIMES:
            x, labels, perm = e.stream(e.DEV[0], regime)
            self.assertEqual(x.shape, (e.EPISODES * 2 * e.BLOCK, e.f.DIM))
            self.assertTrue(all(e.training_pair(s, c) for s, c in labels))
            self.assertTrue(e.np.array_equal(e.np.sort(perm), e.np.arange(len(x))))
            for start in range(0, len(x), 2 * e.BLOCK):
                ep = labels[start:start + 2 * e.BLOCK]
                self.assertEqual(len(set(ep[:, 1 if regime == "shape_var" else 0])), 1)
                self.assertTrue(e.np.all((perm[start:start + 2 * e.BLOCK] >= start) &
                                         (perm[start:start + 2 * e.BLOCK] < start + 2 * e.BLOCK)))
            counts = [sum((labels[:, j] == k)) for j in (0, 1) for k in range(4)]
            self.assertEqual(len(set(counts)), 1)

    def test_held_and_silhouette(self):
        x, labels = e.probes(e.DEV[0], repeats=2)
        held = ~e.np.array([e.training_pair(s, c) for s, c in labels])
        for j in (0, 1):
            self.assertEqual(set(e.np.bincount(labels[held, j])), {4})
        alpha = e.silhouette(x)
        self.assertEqual(alpha.shape, (32, e.f.SIDE ** 2))
        self.assertTrue(e.np.all((alpha >= 0) & (alpha <= 1)))
        a = e.f.render(2, e.f.PALETTE[0], 5.5, 5.5, 2.6)
        b = e.f.render(2, e.f.PALETTE[1], 5.5, 5.5, 2.6)
        self.assertTrue(e.np.array_equal(e.silhouette(a[None]), e.silhouette(b[None])))

    def test_f_learner_and_seed_isolation(self):
        self.assertTrue(set(e.DEV).isdisjoint(e.TEST))
        model = e.f.TemporalSubspace(123)
        x, _, _ = e.stream(e.DEV[0], "shape_var")
        for frame in x[:16]:
            model.observe(frame)
        self.assertEqual(model.n, 16)
        self.assertTrue(e.np.allclose(model.w @ model.w.T, e.np.eye(e.f.K), atol=2e-5))
        self.assertEqual(model.encode(x[:2]).shape, (2, e.f.K))


if __name__ == "__main__":
    unittest.main()
