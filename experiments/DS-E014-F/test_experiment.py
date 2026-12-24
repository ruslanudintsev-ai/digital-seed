"""Structural checks on development seeds only."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("e014f", Path(__file__).with_name("experiment.py"))
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


class ExperimentTests(unittest.TestCase):
    def test_stream_and_split(self):
        x, perm, bins = e.stream(e.DEV[0])
        self.assertEqual(x.shape, (e.SEQUENCES * (2 * e.STEPS + 1), e.DIM))
        self.assertTrue(e.np.array_equal(e.np.sort(perm), e.np.arange(len(x))))
        self.assertTrue(all(s != c for s, c in bins))
        # Check nearest RGB anchor too, including interpolated frames.
        for frame, (s, _) in zip(x, bins):
            rgb = frame.reshape(-1, 3)[e.np.argmax(frame.reshape(-1, 3).sum(axis=1))]
            self.assertNotEqual(int(e.np.argmin(e.np.linalg.norm(e.PALETTE - rgb, axis=1))), s)
        _, labels = e.probes(e.DEV[0], False, 2)
        self.assertTrue(e.np.all(labels[:, 0] != labels[:, 1]))
        _, labels = e.probes(e.DEV[0], True, 2)
        self.assertEqual(len(labels), 32)
        self.assertTrue(set(e.DEV).isdisjoint(e.TEST))

    def test_online_boundary_and_reproducibility(self):
        x, _, _ = e.stream(e.DEV[0])
        a, b = e.TemporalSubspace(123), e.TemporalSubspace(123)
        for frame in x[:32]:
            a.observe(frame)
            b.observe(frame)
        self.assertEqual(a.n, 32)
        self.assertTrue(e.np.array_equal(a.w, b.w))
        self.assertTrue(e.np.allclose(a.w @ a.w.T, e.np.eye(e.K), atol=2e-5))
        self.assertEqual(a.encode(x[:2]).shape, (2, e.K))

    def test_evaluator(self):
        z = e.np.eye(4).repeat(2, axis=0)
        labels = e.np.array([(i, i) for i in range(4) for _ in range(2)])
        scores, center = e.readout(z, labels, z)
        self.assertEqual(e.balanced(scores[:, :4].argmax(axis=1), labels[:, 0]), 1)
        self.assertEqual(e.retrieval(z, z, -z, center)["accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
