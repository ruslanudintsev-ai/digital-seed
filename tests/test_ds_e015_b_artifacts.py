import hashlib
import importlib.util
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'experiments/DS-E015-B'


def read(name):
    return json.loads((HERE/name).read_text(encoding='utf-8'))


class SavedExperimentTests(unittest.TestCase):
    def test_chronology_and_hashes(self):
        start, execution, end = (read(n) for n in ('start.json', 'execution-start.json', 'end.json'))
        self.assertLessEqual(datetime.fromisoformat(start['utc']), datetime.fromisoformat(execution['utc']))
        self.assertLessEqual(datetime.fromisoformat(execution['utc']), datetime.fromisoformat(end['utc']))
        self.assertEqual(start['prereg_sha'], execution['prereg_sha'])
        self.assertEqual(execution['execution_sha'], end['execution_sha'])
        self.assertEqual(end['status'], 'complete')
        self.assertEqual(end['results_sha256'], hashlib.sha256((HERE/'results.json').read_bytes()).hexdigest())
        for name, expected in start['hashes'].items():
            actual = hashlib.sha256((ROOT/name).read_text(encoding='utf-8').encode()).hexdigest()
            self.assertEqual(actual, expected, name)

    def test_counts_and_summary(self):
        data = read('results.json')
        self.assertEqual([x['seed'] for x in data['lives']], list(range(91300, 91308)))
        for life in data['lives']:
            counts = Counter()
            for key, s in life['stats'].items():
                stage, group, count, noise, ambiguity, method = key.split('|')
                counts[stage, group, count, noise, method] += s['n']
                self.assertLessEqual(s['exact'], s['accepted'])
                self.assertLessEqual(s['accepted'], s['n'])
                self.assertLessEqual(s['tp'], s['positives'])
                self.assertLessEqual(s['fp'], s['negatives'])
                if group in ('near', 'unrelated'):
                    self.assertEqual(s['exact'], 0)
            for (stage, group, count, noise, method), n in counts.items():
                self.assertEqual(n, 24 if group in ('old', 'new') else 48)
        spec = importlib.util.spec_from_file_location('analysis_e015b', HERE/'analyze.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.summarize(data), read('summary.json'))


if __name__ == '__main__':
    unittest.main()
