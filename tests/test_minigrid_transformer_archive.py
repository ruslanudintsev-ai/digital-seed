import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts import verify_minigrid_transformer_archive as archive


class TransformerArchiveTest(unittest.TestCase):
    def test_frozen_archive(self):
        self.assertIn("PASS", archive.verify())

    def test_reject_modified_bytes_and_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "archive"
            shutil.copytree(archive.ARCHIVE, folder)
            stage = folder / "stage-0.json"
            raw = stage.read_bytes()
            stage.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "evidence hash"):
                archive.verify(folder)
            stage.write_bytes(raw)
            (folder / "extra.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "archive file set"):
                archive.verify(folder)

    def test_reference_uses_actual_scale_values(self):
        reference = json.loads((archive.SOURCE / "reference.json").read_bytes())
        changed = copy.deepcopy(reference)
        changed["stages"]["100000"]["eligibility"]["fixed"]["wins"][0] -= 1
        with self.assertRaisesRegex(ValueError, "scale reference values"):
            archive.check_reference(changed)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "scale"
            shutil.copytree(archive.scale_archive.ARCHIVE, folder)
            stage = folder / "stage-100000.json"
            stage.write_bytes(stage.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "evidence hash"):
                archive.check_reference(reference, folder)

    def test_comparison_recomputed(self):
        reference = json.loads((archive.SOURCE / "reference.json").read_bytes())
        spec = json.loads((archive.SOURCE / "spec.json").read_bytes())
        stage = json.loads((archive.ARCHIVE / "stage-100000.json").read_bytes())
        self.assertEqual(archive.compare(stage["lives"], reference, 100000, spec),
                         stage["comparison"])
        stage["lives"][0]["probes"]["fixed"]["success_rate"] = 1
        self.assertNotEqual(archive.compare(stage["lives"], reference, 100000, spec),
                            stage["comparison"])


if __name__ == "__main__":
    unittest.main()
