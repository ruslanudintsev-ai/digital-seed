"""Protocol controls and a real separate-process continuation test."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from checkpoint import advance, digest, load, restore, save, state
from models import Models, configure
from world import World, residue

CHILD_CPU = 0.


class ProtocolTests(unittest.TestCase):
    def test_runner_prefix_and_frozen_probes(self):
        import run
        with tempfile.TemporaryDirectory(prefix="seed-run-") as d, patch.object(run, "OUT", Path(d)):
            life = run.Life(137905, False, 1001)
            for _ in life.run_to(1000, lambda: None):
                pass
            before = digest(state(life.world, life.models[0]))
            life.evaluate()
            self.assertEqual(before, digest(state(life.world, life.models[0])))
            life.step()
            self.assertEqual(life.models[0].models["gru"].updates, 1001)
            self.assertEqual(life.models[1].models["gru"].updates, 1001)
            self.assertTrue(np.array_equal(life.arr["pred"][:1000, 0], life.arr["pred"][:1000, 1]))

    def test_split_and_pairing(self):
        a, b = World(137901), World(137901)
        keys = []
        for i in range(1200):
            (ka, va), (kb, vb) = a.step()
            _, (kc, vc) = b.step()
            self.assertEqual(kb, kc)
            np.testing.assert_array_equal(vb[0], vc[0])
            if i < 1000:
                self.assertEqual(ka, kb)
                np.testing.assert_array_equal(va[1], vb[1])
            else:
                self.assertIn(kb, keys[300:1000])
            self.assertTrue(all(0 <= idx < 96 for _, idx in ka + kb))
            if len(ka) > 1:
                self.assertLess(residue(a.seed, ka), 8)
                self.assertLess(residue(a.seed, kb), 8)
            keys.append(ka)

    def test_probes_read_only(self):
        w = World(137902)
        before = digest(vars(w)["keys"].bit_generator.state)
        probes = w.probes(False)
        self.assertEqual(before, digest(w.keys.bit_generator.state))
        for key in probes["combination"][0]:
            self.assertEqual(residue(w.seed, key), 8)
        for key in probes["primitive"][0]:
            self.assertTrue(all(96 <= i < 112 for _, i in key))
        for _ in range(300):
            w.step()
        self.assertTrue(all(k in w.early[1] for k in probes["k1"][0]))
        self.assertTrue(all(k in w.early[2] for k in probes["k2"][0]))
        t = World(137902).probes(True)
        self.assertTrue(all(residue(w.seed, k) == 9 for k in t["combination"][0]))
        self.assertTrue(all(112 <= i < 128 for k in t["primitive"][0] for _, i in k))

    def test_checkpoint_new_process(self):
        global CHILD_CPU
        w, m = World(137903), Models(137903)
        for _ in range(350):
            advance(w, m)
        with tempfile.TemporaryDirectory(prefix="seed-check-") as d:
            path, out = Path(d)/"state.npz", Path(d)/"continuation.json"
            save(path, w, m)
            expected = [advance(w, m) for _ in range(64)]
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                            "--resume", str(path), str(out)], check=True)
            actual = json.loads(out.read_text(encoding="utf-8"))
            CHILD_CPU = actual["cpu_s"]
            self.assertEqual(json.loads(json.dumps(expected)), actual["steps"])

    def test_reject_nested_state(self):
        w, m = World(137904), Models(137904)
        advance(w, m)
        s = copy.deepcopy(state(w, m))
        del s["models"]["gru"]["opt"]["state"][0]["exp_avg"]
        with self.assertRaises(ValueError):
            restore(s)
        s = copy.deepcopy(state(w, m))
        del s["models"]["r6"]["c"]
        with self.assertRaises(ValueError):
            restore(s)
        s = copy.deepcopy(state(w, m))
        del s["models"]["transformer"]["net"]["input.weight"]
        with self.assertRaises(RuntimeError):
            restore(s)
        s = copy.deepcopy(state(w, m))
        del s["world"]["noise"]["state"]["inc"]
        with self.assertRaises((ValueError, KeyError, TypeError)):
            restore(s)


if __name__ == "__main__":
    configure()
    if len(sys.argv) > 1 and sys.argv[1] == "--resume":
        w, m = load(sys.argv[2])
        steps = [advance(w, m) for _ in range(64)]
        Path(sys.argv[3]).write_text(json.dumps({"steps": steps, "cpu_s": time.process_time()}),
                                     encoding="utf-8")
    else:
        unittest.main()

