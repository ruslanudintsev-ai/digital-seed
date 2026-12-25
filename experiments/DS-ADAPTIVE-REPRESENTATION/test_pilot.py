"""Small synthetic unit tests; do not use registered world seeds."""
import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np
from model import D, METHODS, Learner, Life, Stream, digest
from run import load_checkpoint, save_checkpoint
from analyze import scores, recovery, paired


class PilotTests(unittest.TestCase):
    def test_exact_readout_and_reservoir(self):
        gen = np.random.default_rng(42)
        models = [Learner(m, 42) for m in METHODS]
        for i in range(610):
            a, b = gen.normal(size=(2, D))
            y = 1 if gen.normal() >= 0 else -1
            for m in models:
                m.observe(a, b, y)
        for m in models:
            np.testing.assert_array_equal(m.x, models[0].x)
            np.testing.assert_array_equal(m.y, models[0].y)
            m.predict(gen.normal(size=D))
            z = m.x @ m.basis
            zc = z - z.mean(axis=0)
            yc = m.y - m.y.mean()
            coef = np.linalg.solve(zc.T @ zc + np.eye(z.shape[1]), zc.T @ yc)
            np.testing.assert_allclose(m.weight, m.basis @ coef, atol=1e-10, rtol=1e-9)
            self.assertAlmostEqual(m.bias, m.y.mean() - z.mean(axis=0) @ coef, places=10)

    def test_window_and_full_statistics(self):
        gen = np.random.default_rng(43)
        models = [Learner(m, 43) for m in ("candidate", "full", "white")]
        pairs = gen.normal(size=(280, 2, D))
        for a, b in pairs:
            for m in models:
                m.observe(a, b)
        for m in models:
            p = pairs[-256:] if m.window is not None else pairs
            c = (p[:, 0].T @ p[:, 0] + p[:, 1].T @ p[:, 1]) / 2
            t = p[:, 0].T @ p[:, 1]
            np.testing.assert_allclose(m.c, c, atol=1e-11)
            np.testing.assert_allclose(m.t, (t+t.T)/2, atol=1e-11)

    def test_stream_and_life(self):
        s = Stream(44)
        np.testing.assert_allclose(s.q.T @ s.q, np.eye(D), atol=1e-14)
        life = Life(44, methods=("raw",))
        for _ in range(512):
            _, p, y, _, _, _ = life.step()
            self.assertEqual(p, {})
            self.assertIsNone(y)
        self.assertEqual(life.models["raw"].labels, 0)
        _, p, y, _, _, _ = life.step()
        self.assertEqual(p["raw"], 1)
        self.assertIn(y, (-1, 1))

    def test_checkpoint_rejection_and_continuation(self):
        life = Life(45, methods=("candidate",))
        for _ in range(33):
            life.step()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.ckpt"
            save_checkpoint(path, life, "fixture")
            restored = load_checkpoint(path, "fixture")
            for _ in range(20):
                life.step()
                restored.step()
                self.assertEqual(digest(life), digest(restored))
            with self.assertRaises(ValueError):
                load_checkpoint(path, "wrong")
            env = pickle.loads(path.read_bytes())
            env["payload"] += b"bad"
            path.write_bytes(pickle.dumps(env))
            with self.assertRaises(ValueError):
                load_checkpoint(path, "fixture")
            env["payload"] = pickle.dumps({})
            import hashlib
            env["sha256"] = hashlib.sha256(env["payload"]).hexdigest()
            path.write_bytes(pickle.dumps(env))
            with self.assertRaises(ValueError):
                load_checkpoint(path, "fixture")

    def test_metrics(self):
        self.assertEqual(scores("+-+-", "++--")["balanced"], .5)
        self.assertIsNone(scores("++", "++")["balanced"])
        self.assertEqual(recovery("+"*64, "+"*64), {"labels": 64, "censored": False})
        self.assertEqual(recovery("+"*64, "-"*64), {"labels": 64, "censored": True})
        self.assertEqual(paired([.1]*16)["positive"], 16)


if __name__ == "__main__":
    unittest.main()
