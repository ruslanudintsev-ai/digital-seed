import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts import verify_minigrid_pilot_archive as archive


class MiniGridArchiveTest(unittest.TestCase):
    def test_frozen_archive(self):
        self.assertIn("PASS", archive.verify())

    def test_reject_changed_exact_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "archive"
            shutil.copytree(archive.ARCHIVE, folder)
            receipt = folder / "v2/receipt.json"
            receipt.write_bytes(receipt.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "evidence hash"):
                archive.verify(folder)

    def test_summary_is_derived_from_rows(self):
        result = archive.load(archive.ARCHIVE / "v3/results.json")
        spec = archive.load(archive.source(3) / "spec.json")
        lives = copy.deepcopy(result["lives"])
        lives[1]["methods"]["table"]["checkpoints"]["4096"]["probes"]["empty"]["episodes"][0]["success"] = True
        self.assertNotEqual(archive.recompute(lives, spec), result["summary"])

    def test_compact_trace_rejects_frames(self):
        result = archive.load(archive.ARCHIVE / "v3/results.json")
        spec = archive.load(archive.source(3) / "spec.json")
        raw = (archive.ARCHIVE / "v3/trace.jsonl").read_bytes()
        lines = raw.splitlines()
        first = json.loads(lines[0])
        first["steps"][0]["observation"] = "synthetic"
        lines[0] = json.dumps(first).encode()
        with self.assertRaisesRegex(ValueError, "compact step"):
            archive.verify_compact(b"\n".join(lines), result, spec)


if __name__ == "__main__":
    unittest.main()
