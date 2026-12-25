import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import unittest
import pickle
import numpy as np
import diagnostic as d
import report as r


class DiagnosticTests(unittest.TestCase):
    def test_state_size_serialization(self):
        live = d.historical.Learner("r6", 13)
        state = pickle.loads(pickle.dumps(vars(live), protocol=5))
        np.testing.assert_array_equal(state["basis"], live.basis)
        self.assertEqual(state["rng"].bit_generator.state, live.rng.bit_generator.state)

    def test_ridge_intercept_and_penalty(self):
        x = np.array([[1., 2.], [2., 1.], [4., 0.], [3., 2.]])
        y = np.array([-1., 1., 1., -1.])
        beta, bias = d.fit(x, y)
        design = np.column_stack((x, np.ones(len(x))))
        penalty = np.diag([1., 1., 0.])
        exact = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        np.testing.assert_allclose(np.r_[beta, bias], exact, atol=1e-12)

    def test_orthogonal_controls(self):
        g = np.random.default_rng(17)
        a, b = g.normal(size=(2, 100, 32))
        y = np.where(b[:, 0] > 0, 1., -1.)
        f = np.concatenate((a, b), axis=1)
        rot = np.concatenate(((a+b)/np.sqrt(2), (a-b)/np.sqrt(2)), axis=1)
        dup = np.concatenate((b, b), axis=1)/np.sqrt(2)
        np.testing.assert_allclose(d.score(d.fit(f, y), f), d.score(d.fit(rot, y), rot), atol=1e-10)
        np.testing.assert_allclose(d.score(d.fit(b, y), b), d.score(d.fit(dup, y), dup), atol=1e-10)

    def test_native_and_reservoir(self):
        g = np.random.default_rng(19)
        a, b = g.normal(size=(2, 600, 32))
        y = np.where(b[:, 0] + a[:, 1] > 0, 1., -1.)
        live = d.historical.Learner("r6", 13)
        rg = d.world.rng(13, 30)
        c, t, idx = np.zeros((32, 32)), np.zeros((32, 32)), []
        for i, (aa, bb, yy) in enumerate(zip(a, b, y), 1):
            live.predict(bb)
            live.observe(aa, bb, yy)
            c += .5*(np.outer(aa, aa)+np.outer(bb, bb))
            cross = np.outer(aa, bb)
            t += .5*(cross+cross.T)
            if i <= 512:
                idx.append(i-1)
            else:
                slot = int(rg.integers(i))
                if slot < 512:
                    idx[slot] = i-1
            if i % 16 == 0:
                lc, lt, ln = c.copy(), t.copy(), i
        before = d.historical.digest(live)
        errors, _ = d.check_native(live, a, b, y, idx, b[:10], c, t, lc, lt, ln, rg.bit_generator.state)
        self.assertLess(errors["score"], 1e-8)
        self.assertEqual(before, d.historical.digest(live))
        u = d.basis_check(live.basis)
        np.testing.assert_allclose(u @ u.T @ live.basis, live.basis, atol=1e-10)

    def test_snapshot_readonly(self):
        g = np.random.default_rng(23)
        a, b = g.normal(size=(2, 100, 32))
        y = np.where(b[:, 0] > 0, 1., -1.)
        live = d.historical.Learner("r6", 13)
        c, t = np.zeros((32, 32)), np.zeros((32, 32))
        for i, (aa, bb, yy) in enumerate(zip(a, b, y), 1):
            live.predict(bb)
            live.observe(aa, bb, yy)
            c += .5*(np.outer(aa, aa)+np.outer(bb, bb))
            cross = np.outer(aa, bb)
            t += .5*(cross+cross.T)
            if i % 16 == 0:
                lc, lt, ln = c.copy(), t.copy(), i
        probes = {k: (np.stack((a, b), axis=1), y) for k in d.GROUPS}
        maps = d.maps(13)
        maps["seed"] = 13
        before = d.historical.digest(live)
        archive = {}
        audit = (c, t, lc, lt, ln, d.world.rng(13, 30).bit_generator.state)
        result = d.snapshot(live, a, b, y, list(range(100)), probes, maps, audit, archive, 100, d.Meter())
        self.assertEqual(before, d.historical.digest(live))
        self.assertIn("native", result["metrics"]["combination"])
        self.assertNotIn("k2", result["metrics"])
        self.assertIn("100/B", archive)

    def test_metrics_and_invalid(self):
        y = np.array([-1, -1, 1, 1])
        p = np.array([-1, 1, 1, 1])
        self.assertEqual(d.ba(y, p), .75)
        self.assertEqual(r.recompute(y, p), .75)
        with self.assertRaises(ValueError):
            r.recompute(y[:2], p[:2])
        with self.assertRaises(ValueError):
            d.basis_check(np.zeros((32, 6)))

    def test_bootstrap_pairing(self):
        methods = set(m for pair in r.PRIMARY+r.SECONDARY for m in pair) | {"native", "full_b"}
        worlds = []
        for i in range(8):
            metrics = {m: .8 for m in methods}
            metrics["full_B"] += i / 1000
            snapshots = {str(p): {"metrics": {g: metrics for g in d.GROUPS},
                                  **dict.fromkeys(("full_n", "reservoir_n", "state_pickle_bytes",
                                                   "history_bytes_used", "history_bytes_allocated"), p)}
                         for p in r.POINTS}
            worlds.append({"snapshots": snapshots, "online_ba": {"all": .8}})
        summary = r.aggregate(worlds)
        entry = summary["primary_pp"]["combination/full_B-native"]
        self.assertAlmostEqual(entry["mean"], .35)
        np.testing.assert_allclose(entry["worlds"], np.arange(8)/10, atol=1e-12)
        self.assertEqual(entry["decision"], "NO_SUPPORT_AT_1PP")
        self.assertEqual(summary["energy"], "NOT_MEASURED")



class SafetyTests(unittest.TestCase):
    def test_trained_snapshot_roundtrip(self):
        g = np.random.default_rng(29)
        a, b = g.normal(size=(2, 600, 32))
        y = np.where(b[:, 0] > a[:, 1], 1., -1.)
        live = d.historical.Learner("r6", 13)
        for aa, bb, yy in zip(a, b, y):
            live.predict(bb)
            live.observe(aa, bb, yy)
        live.predict(b[0])
        before = d.historical.digest(live)
        fields = pickle.loads(pickle.dumps(vars(live), protocol=5))
        restored = d.historical.Learner.__new__(d.historical.Learner)
        vars(restored).update(fields)
        self.assertEqual(before, d.historical.digest(restored))
        for aa, bb, yy in zip(a[:20], b[:20], y[:20]):
            self.assertEqual(live.predict(bb), restored.predict(bb))
            live.observe(aa, bb, yy)
            restored.observe(aa, bb, yy)
        self.assertEqual(d.historical.digest(live), d.historical.digest(restored))

    def test_worker_and_overwrite_refusal(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import run
        from safety import write_new
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"results"
            with patch.object(run, "OUT", out):
                with self.assertRaises(RuntimeError):
                    run.worker("test", run.CFG["test"][0])
                out.mkdir()
                with patch.object(run.register, "verify"):
                    with self.assertRaises(FileExistsError):
                        run.phase("dev")
                path = out/"artifact.json"
                write_new(path, {"value": 1})
                with self.assertRaises(FileExistsError):
                    write_new(path, {"value": 2})
                self.assertIn("1", path.read_text(encoding="utf-8"))
                with self.assertRaises(RuntimeError):
                    run.validate_gate(True)

    def test_json_safety(self):
        import tempfile
        from pathlib import Path
        from safety import write_new
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"safe.json"
            for value in ("C:/example/file", "/home/example/file", "ghp_"+"a"*20):
                with self.assertRaises(ValueError):
                    write_new(path, {"error": value})
                self.assertFalse(path.exists())
            write_new(path, {"error_type": "ValueError", "file": "dev/result.json"})


if __name__ == "__main__":
    unittest.main()
