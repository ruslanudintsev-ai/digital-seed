"""Development-only checks for the E016-C experiment."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("e016c", Path(__file__).with_name("run.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class ExperimentTests(unittest.TestCase):
    def test_budgets_tokens_and_sensor(self):
        target, prior, latent, world = m.make_worlds(m.DEV, "mixed-50")
        self.assertEqual(len(target[0]), 256)
        self.assertEqual([sum(map(len, g)) for g in target[1]], [32, 32, 32])
        tokens = lambda s: {y for g in s[1] for rows in g for _, y in rows}
        self.assertTrue(tokens(target).isdisjoint(tokens(prior)))
        self.assertEqual(len(tokens(target)), 24)
        self.assertEqual(len(latent), 256)
        self.assertGreater(m.np.linalg.norm(world.signal.T @ world.noise), 0)

    def test_shuffle_and_checkpoint_continuation(self):
        stream, _, _, _ = m.make_worlds(m.DEV, "reference")
        model = m.Shuffled(m.DEV)
        for pair in stream[0][:19]:
            model.observe_pair(*pair)
        restored = m.restore(model.state())
        self.assertEqual(model.state(), restored.state())
        for pair in stream[0][19:40]:
            self.assertEqual(model.observe_pair(*pair), restored.observe_pair(*pair))
        self.assertEqual(model.state(), restored.state())
        p = m.permutation(m.DEV, 0)
        self.assertTrue(m.np.all(p != m.np.arange(m.BLOCK)))

    def test_shuffle_stat_matches_permuted_cross_products(self):
        stream, _, _, _ = m.make_worlds(m.DEV, "reference")
        model = m.Shuffled(m.DEV)
        pairs = stream[0][:m.BLOCK]
        for pair in pairs:
            model.observe_pair(*pair)
        left = m.np.asarray([p[0] for p in pairs])[m.permutation(m.DEV, 0)]
        right = m.np.asarray([p[1] for p in pairs])
        cross = left.T @ right
        m.np.testing.assert_allclose(model.stat, (cross + cross.T) / 2, atol=1e-10)

    def test_probes_do_not_train_and_budgets_match(self):
        target, prior, _, _ = m.make_worlds(m.DEV, "mixed-25")
        for method in m.METHODS:
            for cond in m.CONDITIONS:
                row = m.run_condition(method, cond, m.DEV, target, prior)
                self.assertTrue(row["checkpoint"])
                self.assertEqual(row["pairs"], 32 if cond == "fresh" else 352)
                self.assertEqual(row["examples"], 32 if cond == "fresh" else 96)

if __name__ == "__main__":
    unittest.main()
