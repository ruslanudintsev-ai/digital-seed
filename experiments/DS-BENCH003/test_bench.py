import unittest
import run


class TestProtocol(unittest.TestCase):
    def test_stream(self):
        a, b = run.stream(123), run.stream(123)
        self.assertEqual(a, b)
        self.assertEqual(len(a[2]), 128)
        self.assertEqual(len(set(a[1].values())), 3)
        self.assertTrue(set(run.DEV).isdisjoint(run.TEST))

    def test_feedback_and_rejection(self):
        p = run.pixels(run.np.random.default_rng(1), 0)
        m = run.Model("temporal", 1, [], False)
        m.learn([p], "opaque", run.np.random.default_rng(1))
        labels, score = m.predict([p])
        self.assertEqual(labels, ["opaque"])
        self.assertAlmostEqual(float(score[0]), 0)

    def test_raw(self):
        p = run.pixels(run.np.random.default_rng(1), 0)
        m = run.Model("raw", 1, [], False)
        m.learn([p], "opaque", run.np.random.default_rng(1))
        self.assertEqual(m.predict([p])[0], ["opaque"])


if __name__ == "__main__":
    unittest.main()
