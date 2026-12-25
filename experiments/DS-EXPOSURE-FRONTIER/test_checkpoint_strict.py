"""Post-run checkpoint hardening tests, isolated synthetic state only."""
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
import checkpoint_strict as strict
from models import Models, configure
from world import World

HERE = Path(__file__).resolve().parent
CHILD_CPU = 0.


class StrictTests(unittest.TestCase):
    def test_resume(self):
        global CHILD_CPU
        w, m = World(137907), Models(137907)
        for _ in range(350):
            checkpoint.advance(w, m)
        with tempfile.TemporaryDirectory(prefix="seed-strict-") as d:
            path, output = Path(d)/"state.npz", Path(d)/"result.json"
            strict.save(path, w, m)
            expected = [checkpoint.advance(w, m) for _ in range(64)]
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                            "--resume", str(path), str(output)], check=True)
            actual = json.loads(output.read_text(encoding="utf8"))
            CHILD_CPU = actual["cpu_s"]
            self.assertEqual(json.loads(json.dumps(expected)), actual["steps"])

    def test_nested_rejection(self):
        w, m = World(137908), Models(137908)
        for _ in range(3):
            checkpoint.advance(w, m)
        original = checkpoint.state(w, m)
        mutations = [
            lambda s: s["models"]["gru"]["opt"]["param_groups"][0].pop("lr"),
            lambda s: s["world"]["early"].pop(1),
            lambda s: s["models"]["ridge"].update(xx=np.zeros((1, 1))),
            lambda s: s["models"]["r6"].update(basis=np.zeros((1, 1))),
            lambda s: s["models"]["r6"].pop("bias"),
            lambda s: s["world"]["noise"]["state"].pop("inc"),
            lambda s: s["models"]["gru"]["opt"]["state"][0].pop("exp_avg"),
            lambda s: s["models"]["transformer"]["net"].pop("input.weight"),
        ]
        with tempfile.TemporaryDirectory(prefix="seed-strict-bad-") as d:
            path = Path(d)/"bad.npz"
            for mutate in mutations:
                bad = copy.deepcopy(original)
                mutate(bad)
                tree, arrays = checkpoint.pack(bad)
                meta = {"tree": tree, "sha256": checkpoint.fingerprint(tree, arrays)}
                data = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
                with path.open("wb") as f:
                    np.savez(f, metadata=data, **arrays)
                with self.assertRaises((ValueError, KeyError, TypeError)):
                    strict.load(path)


if __name__ == "__main__":
    configure()
    if len(sys.argv) > 1 and sys.argv[1] == "--resume":
        w, m = strict.load(sys.argv[2])
        steps = [checkpoint.advance(w, m) for _ in range(64)]
        Path(sys.argv[3]).write_text(json.dumps({"steps": steps, "cpu_s": time.process_time()}),
                                     encoding="utf8")
    else:
        start = time.perf_counter()
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(StrictTests))
        record = {"status": "PASS" if result.wasSuccessful() else "FAIL", "tests": result.testsRun,
                  "nested_corruptions": 8, "continuation_steps": 64,
                  "cpu_s": time.process_time()+CHILD_CPU, "wall_s": time.perf_counter()-start,
                  "scope": "Post-run synthetic checkpoint validation; no DEV/TEST retraining",
                  "rss_bytes": psutil.Process().memory_info().rss}
        (HERE/"results"/"postrun_checkpoint.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")
        if not result.wasSuccessful():
            raise SystemExit(1)
