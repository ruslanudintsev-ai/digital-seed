import hashlib
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


class ResultsTests(unittest.TestCase):
    def test_prereg_hashes(self):
        manifest = json.loads((HERE / 'prereg.json').read_text(encoding='utf-8'))
        for name, digest in manifest['sha256'].items():
            raw = (HERE / name).read_bytes().replace(b'\r\n', b'\n')
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)

    def test_complete_and_consistent(self):
        r = json.loads((HERE / 'results.json').read_text(encoding='utf-8'))
        self.assertEqual(r['status'], 'COMPLETE')
        self.assertEqual(r['energy'], 'NOT_MEASURED')
        self.assertLessEqual(r['worker_cpu_seconds'], 300)
        for name, worker in r['methods'].items():
            self.assertLessEqual(worker['peak_rss'] - worker['runtime_baseline_rss'], 2**30)
            self.assertEqual([w['seed'] for w in worker['worlds']], list(range(440100, 440108)))
            for world in worker['worlds']:
                for mode, row in world['modes'].items():
                    self.assertEqual(row['primary']['observations'], 256)
                    self.assertEqual(row['continual']['observations'], 384)
                    self.assertEqual(row['primary']['optimizer_steps'], 0 if mode == 'native' else 128)
                    self.assertEqual(row['continual']['optimizer_steps'], 0 if mode == 'native' else 192)
                    for snap in row['primary']['snapshots'].values():
                        s = snap['scores']['held']
                        self.assertGreaterEqual(s['loss_bits'], 0)
                        self.assertTrue(0 <= s['accuracy'] <= 1)
                        self.assertTrue(0 <= s['goal_success'] <= 1)


if __name__ == '__main__':
    unittest.main()
