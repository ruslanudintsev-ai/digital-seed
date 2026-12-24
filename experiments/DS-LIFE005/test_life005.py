"""Small synthetic checks, independent of development and test seeds."""
import importlib.util
import pickle
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('life005', Path(__file__).with_name('run.py'))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


class Checks(unittest.TestCase):
    def test_equivalent_values_and_frozen_assessment(self):
        for width in run.WIDTHS:
            world = run.World(12345, width)
            data = list(run.life.stream(world, 12345))[:64]
            planner, q = run.life.Planner(data), run.life.Q(data)
            for depth, layer in enumerate(world.layers):
                for state in layer:
                    for goal in run.GOALS:
                        self.assertEqual(run.values(planner, depth, state, goal),
                                         run.values(q, depth, state, goal))
            seen = {tuple(r[:3]) for r in data}
            p = run.evaluate(planner, world, seen)
            v = run.evaluate(q, world, seen)
            self.assertEqual(p, v)
            self.assertTrue(all(0 <= path[1] <= 4 for path in p['paths']))

    def test_reserved_and_stream(self):
        world = run.World(6789, 24)
        data = list(run.life.stream(world, 6789))
        self.assertEqual(len(data), 512)
        for e in range(128):
            episode = data[e*4:e*4+4]
            self.assertNotEqual(tuple(r[2] for r in episode), run.life.reserved(e % 8))
            for d, s, a, n in episode:
                self.assertEqual(world.step(d, s, a), n)

    def test_random_guesses_are_one_hot(self):
        r = run.random_control(run.World(12345, 12), 1)
        self.assertTrue(all(sum(p[2]) == 1 for p in r['paths']))


if __name__ == '__main__':
    unittest.main()
