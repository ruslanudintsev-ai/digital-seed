import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gate


def identity():
    return [[float(i == j) for j in range(gate.N)] for i in range(gate.N)]


class GateTests(unittest.TestCase):
    def test_normalization(self):
        matrices = [identity(), identity()]
        emissions = [0.9, 0.1, 0.5, 0.5, 0.5]
        p, q = gate.predict(gate.uniform(), 0, matrices, emissions)
        self.assertAlmostEqual(sum(q), 1)
        self.assertAlmostEqual(p + (1 - p), 1)
        for y in (0, 1):
            self.assertAlmostEqual(sum(gate.reveal(q, y, emissions)), 1)
        for matrix in gate.marginals(matrices, 8):
            self.assertAlmostEqual(sum(matrix), 1)

    def test_no_information(self):
        matrices = [identity(), identity()]
        emissions = [0.5] * gate.N
        pairs = [(i % 2, (i // 2) % 2) for i in range(12)]
        for _, full, root, six, uniform in gate.predictions(pairs, matrices, emissions):
            for p in (full, root, six, uniform):
                self.assertAlmostEqual(p, 0.5)
                self.assertAlmostEqual(gate.cross_entropy(full, p), 1)

    def test_informative_history(self):
        matrices = [identity(), identity()]
        emissions = [0.9, 0.1, 0.5, 0.5, 0.5]
        prior = [0.5, 0.5, 0, 0, 0]
        belief = gate.filter_pairs(prior, [(0, 1)] * 6, matrices, emissions)
        p, _ = gate.predict(belief, 0, matrices, emissions)
        self.assertGreater(p, 0.89)
        self.assertLess(gate.cross_entropy(p, p), gate.cross_entropy(p, 0.5))

    def test_prequential_and_window_causality(self):
        matrices = [identity(), identity()]
        emissions = [0.9, 0.1, 0.7, 0.3, 0.5]
        pairs = [(i % 2, i % 2) for i in range(16)]
        changed = pairs[:]
        changed[9:] = [(x, 1 - y) for x, y in pairs[9:]]
        a = list(gate.predictions(pairs, matrices, emissions))
        b = list(gate.predictions(changed, matrices, emissions))
        self.assertEqual(a[:4], b[:4])  # includes prediction at t=9
        changed = pairs[:]
        changed[0] = (0, 1)
        c = list(gate.predictions(changed, matrices, emissions))
        self.assertEqual(a[1][2:], c[1][2:])  # root and six at t=7

    def test_regeneration(self):
        t, e = gate.system(17)
        self.assertEqual((t, e), gate.system(17))
        self.assertEqual(gate.probe(17, t, e, 20), gate.probe(17, t, e, 20))
        for matrix in t:
            for row in matrix:
                self.assertAlmostEqual(sum(row), 1)

    def test_hash_lock(self):
        gate.verify_lock()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hashes = {}
            for name in gate.LOCK_FILES:
                (root / name).write_bytes(b"original")
                hashes[name] = gate.digest(b"original")
            (root / "manifest.json").write_text(json.dumps({
                "python": gate.platform.python_version(), "sha256": hashes}), encoding="utf-8")
            with patch.object(gate, "HERE", root):
                gate.verify_lock()
                (root / "gate.py").write_bytes(b"changed")
                with self.assertRaisesRegex(RuntimeError, "Hash mismatch"):
                    gate.verify_lock()


if __name__ == "__main__":
    unittest.main()
