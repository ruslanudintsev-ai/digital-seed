import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts import verify_minigrid_eligibility_v2_archive as archive


class EligibilityArchiveTest(unittest.TestCase):
    def test_frozen_archive(self):
        self.assertIn("PASS", archive.verify())

    def test_reject_byte_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "archive"
            shutil.copytree(archive.ARCHIVE, folder)
            receipt = folder / "test/receipt.json"
            receipt.write_bytes(receipt.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "evidence hash"):
                archive.verify(folder)

    def test_summary_and_trace_are_derived(self):
        result = json.loads((archive.ARCHIVE / "test/results.json").read_bytes())
        lives = copy.deepcopy(result["lives"])
        spec = json.loads((archive.SOURCE / "spec.json").read_bytes())
        row = lives[0]["methods"]["eligibility"]["checkpoints"]["4096"]["probes"]["fixed"]["episodes"][0]
        row["success"] = not row["success"]
        self.assertNotEqual(archive.summarize(lives, spec), result["summary"])
        row["actions"][0] += 1
        self.assertNotEqual(archive.trace_bytes(lives), (archive.ARCHIVE / "test/trace.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
