import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('bench004', Path(__file__).with_name('experiment.py'))
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


class BenchmarkTests(unittest.TestCase):
    def test_frozen_world_and_split(self):
        e = bench.load_e024()
        for seed in bench.DEV:
            held, _, _, truth, stream, _ = e.world(seed)
            self.assertEqual(e.world(seed), e.world(seed))
            self.assertEqual(len(stream), 256)
            self.assertTrue(all((k & 15) not in held and truth[k] == y for k, y in stream))
            self.assertTrue(e.identifiable(set(range(16)) - set(held)))

    def test_score_and_goal(self):
        e = bench.load_e024()
        held, _, _, truth, _, _ = e.world(bench.DEV[0])
        keys = [k for k in range(64) if (k & 15) in held]
        perfect = bench.score(lambda ks: [truth[k] for k in ks], keys, truth)
        self.assertEqual(perfect['accuracy'], 1)
        self.assertEqual(perfect['goal_regret'], 0)
        chance = bench.score(lambda ks: [[.5]*3 for _ in ks], keys, truth)
        self.assertAlmostEqual(chance['loss_bits'], 1)

    def test_statistical_frozen_prediction(self):
        e = bench.load_e024()
        for name in ('mixture', 'flat'):
            m = bench.Statistical(name, e)
            m.update([(0, (1, 0, 1))], 'native', [], None)
            import json
            before = json.dumps([x.__dict__ for x in m.models])
            m.predict(list(range(64)))
            self.assertEqual(before, json.dumps([x.__dict__ for x in m.models]))

    def test_disjoint_seeds(self):
        self.assertFalse(set(bench.DEV) & set(bench.SEEDS))


if __name__ == '__main__':
    unittest.main()
