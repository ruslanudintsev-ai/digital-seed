import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "online_pair_archive", ROOT / "scripts/verify_online_pair_archive.py")
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class OnlinePairArchiveTests(unittest.TestCase):
    def test_balanced_accuracy_and_invalid_labels(self):
        self.assertEqual(archive.ba(np.array([1, 1, -1]), np.array([1, -1, -1])), .75)
        with self.assertRaises(ValueError):
            archive.ba(np.array([1, 1]), np.array([1, 1]))
        with self.assertRaises(ValueError):
            archive.ba(np.array([1, -1]), np.array([0, -1]))

    def test_paired_interval(self):
        idx = np.array([[0, 0], [1, 1], [0, 1]])
        np.testing.assert_allclose(archive.interval([0, 1], idx, 0), [0, 1])

    def test_rejects_unlisted_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            (here / "POPPER.md").write_text("", encoding="utf-8")
            (here / "evidence-manifest.json").write_text(
                json.dumps({"sha256": {"report.json": "0" * 64}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "release list mismatch"):
                archive.verify_files(here)

    def test_rejects_changed_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            sha = "0" * 64
            (here / "POPPER.md").write_text(f"RELEASE report.json {sha}\n", encoding="utf-8")
            (here / "evidence-manifest.json").write_text(
                json.dumps({"sha256": {"report.json": sha}}), encoding="utf-8")
            (here / "evidence").mkdir()
            (here / "evidence/report.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "evidence hash"):
                archive.verify_files(here)


if __name__ == "__main__":
    unittest.main()
