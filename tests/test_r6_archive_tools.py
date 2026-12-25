import io
import unittest
import zipfile

import numpy as np

from scripts.scan_archive_privacy import inspect
from scripts.verify_r6_plateau_archive import child, verify_files, ROOT


class ArchiveToolsTest(unittest.TestCase):
    def test_archive_hashes(self):
        sources, artifacts = verify_files()
        self.assertEqual((sources, artifacts), (15, 32))
        with self.assertRaises(ValueError):
            child(ROOT, "../outside")

    def test_compressed_string_detection(self):
        array = io.BytesIO()
        np.save(array, np.array(["C:" + "/private/example"]))
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("values.npy", array.getvalue())
        self.assertEqual(len(inspect(archive.getvalue(), "fixture.npz")), 1)

    def test_numeric_arrays_are_safe(self):
        array = io.BytesIO()
        np.save(array, np.arange(128))
        self.assertEqual(inspect(array.getvalue(), "fixture.npy"), [])


if __name__ == "__main__":
    unittest.main()
