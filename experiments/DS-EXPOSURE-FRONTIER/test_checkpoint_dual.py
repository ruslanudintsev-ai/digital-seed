"""Post-run synthetic two-arm continuation and rejection checks."""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import numpy as np
import psutil
import checkpoint
import checkpoint_dual as dual
from models import Models, configure
from world import World

HERE = Path(__file__).resolve().parent
CHILD_CPU = 0.


class DualTests(unittest.TestCase):
    def test_two_arm_resume(self):
        global CHILD_CPU
        w, arms = World(137909), [Models(137909)]
        for _ in range(1008):
            dual.advance(w, arms)
        with tempfile.TemporaryDirectory(prefix="seed-dual-") as d:
            path, output = Path(d)/"state.npz", Path(d)/"result.json"
            dual.save(path, w, arms)
            expected = [dual.advance(w, arms) for _ in range(64)]
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                            "--resume", str(path), str(output)], check=True)
            actual = json.loads(output.read_text(encoding="utf8"))
            CHILD_CPU = actual["cpu_s"]
            self.assertEqual(json.loads(json.dumps(expected)), actual["steps"])

    def test_missing_arm_or_slot(self):
        w, arms = World(137910), [Models(137910)]
        for _ in range(1001):
            dual.advance(w, arms)
        original = dual.state(w, arms)
        with tempfile.TemporaryDirectory(prefix="seed-dual-bad-") as d:
            path = Path(d)/"bad.npz"
            for mutate in (
                lambda s: s["models"].pop(),
                lambda s: s["models"][1]["transformer"]["opt"]["state"][0].pop("exp_avg"),
                lambda s: s["models"][1]["r6"].pop("c"),
                lambda s: s["world"]["limited"]["state"].pop("inc"),
            ):
                bad = copy.deepcopy(original)
                mutate(bad)
                tree, arrays = checkpoint.pack(bad)
                meta = {"tree": tree, "sha256": checkpoint.fingerprint(tree, arrays)}
                with path.open("wb") as f:
                    np.savez(f, metadata=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays)
                with self.assertRaises((ValueError, KeyError, TypeError)):
                    dual.load(path)


if __name__ == "__main__":
    configure()
    if len(sys.argv) > 1 and sys.argv[1] == "--resume":
        w, arms = dual.load(sys.argv[2])
        steps = [dual.advance(w, arms) for _ in range(64)]
        Path(sys.argv[3]).write_text(json.dumps({"steps": steps, "cpu_s": time.process_time()}),
                                     encoding="utf8")
    else:
        start = time.perf_counter()
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DualTests))
        record = {"status": "PASS" if result.wasSuccessful() else "FAIL", "tests": result.testsRun,
                  "nested_corruptions": 4, "continuation_steps": 64, "arms": 2,
                  "cpu_s": time.process_time()+CHILD_CPU, "wall_s": time.perf_counter()-start,
                  "scope": "Post-run synthetic two-arm checkpoint validation; no DEV/TEST retraining",
                  "rss_bytes": psutil.Process().memory_info().rss}
        (HERE/"results"/"postrun_dual_checkpoint.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")
        if not result.wasSuccessful():
            raise SystemExit(1)
