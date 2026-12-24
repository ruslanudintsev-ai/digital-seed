import json
import unittest
from pathlib import Path
import experiment as e


class ExperimentTests(unittest.TestCase):
    def test_development_world(self):
        row = e.run_world(e.DEV)
        self.assertEqual(row["models"]["factor"]["goals"], [1, 1, 1])
        self.assertEqual(row["models"]["table"]["prediction"], .25)

    def test_registered_results(self):
        data = json.loads(Path(__file__).with_name("results.json").read_text())
        self.assertEqual([w["seed"] for w in data["worlds"]], list(e.SEEDS))
        self.assertEqual(e.summarize(data["worlds"]), data["summary"])
        self.assertTrue(all(w["models"]["factor"]["goals"][0] ==
                            w["models"]["factor"]["goals"][2] for w in data["worlds"]))


if __name__ == "__main__":
    unittest.main()
