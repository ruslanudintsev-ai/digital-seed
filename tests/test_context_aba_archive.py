import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.verify_context_aba_archive import ARCHIVE, verify


class ContextAbaArchiveTest(unittest.TestCase):
    def test_archive(self):
        self.assertTrue(verify().startswith("PASS"))

    def test_changed_evidence_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "archive"
            shutil.copytree(ARCHIVE, archive)
            with (archive / "test/rows.jsonl").open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "evidence hash"):
                verify(archive)

    def test_changed_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)
            (archive / "manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest hash"):
                verify(archive)
