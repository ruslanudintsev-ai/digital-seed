import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("experiment", Path(__file__).with_name("run.py"))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)

class Tests(unittest.TestCase):
    def test_threshold_and_auc(self):
        rows = [(0.1, True, True), (0.2, False, False), (0.3, True, True), (0.4, False, False)]
        self.assertEqual(b.threshold(rows), 0.1)
        self.assertEqual(b.threshold(rows, 0), 0.1)
        self.assertEqual(b.curve(rows)[0], 0.75)
        self.assertEqual(b.summarize(rows, 0.2)["false_accept"], 0.5)
        tied = [(1., True, True), (1., False, False)]
        self.assertEqual(b.curve(tied)[0], 0.5)

    def test_matched_generator(self):
        pixels, anchor = b.image(123, 0, False)
        same, _ = b.image(123, 0, False, anchor, (0, 1, 3))
        self.assertEqual(pixels, same)
        natural, _ = b.image(124, 0, True)
        matched, _ = b.image(124, 0, True, anchor, (0, 1, 3))
        self.assertNotEqual(natural, matched)

    def test_labels_and_restart(self):
        train, probes, _ = b.make_data(98001)
        for method in b.METHODS:
            left = b.trajectory(98001, method, train, probes, ["a", "b", "c", "d"], True)
            right = b.trajectory(98001, method, train, probes, ["z", "y", "x", "w"], True)
            self.assertEqual(left, right)
            self.assertEqual(set(left), set(b.STAGES))
            self.assertEqual(sum(k for _,k,_ in left[68]), 48)

if __name__ == "__main__":
    unittest.main()
