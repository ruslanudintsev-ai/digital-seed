import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts.verify_context_evidence_gate_archive import (
    ARCHIVE, SOURCE, load, recompute, verify, verify_rows,
)


class ContextEvidenceGateArchiveTest(unittest.TestCase):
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

    def test_row_scope_and_metric_changes(self):
        config = load(SOURCE / "config.json")
        rows = [json.loads(line) for line in (ARCHIVE / "dev/rows.jsonl").read_bytes().splitlines()]
        changed = copy.deepcopy(rows)
        changed[0]["seed"] = config["test_seeds"][0]
        with self.assertRaisesRegex(ValueError, "row identities"):
            verify_rows(changed, "dev", config)
        changed = copy.deepcopy(rows)
        changed[0]["methods"]["gate"]["phases"]["1"]["early"] += 1
        with self.assertRaisesRegex(ValueError, "early decomposition"):
            verify_rows(changed, "dev", config)
        self.assertNotEqual(recompute(changed, config), load(ARCHIVE / "dev/summary.json"))
