import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts import verify_minigrid_exposure_scale_archive as archive


class ExposureArchiveTest(unittest.TestCase):
    def test_frozen_archive(self):
        self.assertIn("BUDGET_STOP", archive.verify())

    def test_reject_changed_bytes_and_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "archive"
            shutil.copytree(archive.ARCHIVE, folder)
            stage = folder / "stage-0.json"
            original = stage.read_bytes()
            stage.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "evidence hash"):
                archive.verify(folder)
            stage.write_bytes(original)
            (folder / "extra.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "archive file set"):
                archive.verify(folder)

    def test_summary_and_budget_are_derived(self):
        def read(name):
            return json.loads((archive.ARCHIVE / name).read_bytes())

        spec = json.loads((archive.SOURCE / "spec.json").read_bytes())
        stages = [read(f"stage-{step}.json") for step in archive.STEPS]
        baseline = stages[0]["summary"]
        rows = copy.deepcopy(stages[-1]["lives"])
        rows[0]["eligibility"]["probes"]["fixed"]["wins"] -= 1
        self.assertNotEqual(archive.summarize(rows, spec, baseline), stages[-1]["summary"])
        status = read("status.json")
        supervisor = read("supervisor.json")
        self.assertGreater(archive.check_budget(stages, status, supervisor, spec), 7200)
        status["status"] = "SATURATED"
        with self.assertRaisesRegex(ValueError, "stop status"):
            archive.check_budget(stages, status, supervisor, spec)
        status["status"] = "BUDGET_STOP"
        supervisor["peak_combined_rss_sample_bytes"] = spec["rss_limit_bytes"] + 1
        with self.assertRaisesRegex(ValueError, "resource budget"):
            archive.check_budget(stages, status, supervisor, spec)


if __name__ == "__main__":
    unittest.main()
