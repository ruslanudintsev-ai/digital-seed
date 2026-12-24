"""Verify recorded observation and replay budgets without retraining."""
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class RecordedResults(unittest.TestCase):
    def test_budgets(self):
        original = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        continuation = json.loads((HERE / "continuation.json").read_text(encoding="utf-8"))
        key = lambda r: (r["n"], r["seed"], r["method"])
        replacements = {key(r): r for r in continuation}
        rows = [replacements.get(key(r), r) for r in original]
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({key(r) for r in rows}), 40)
        for r in rows:
            self.assertEqual(r["status"], "complete")
            self.assertEqual(r["observations"], 3 * r["n"])
            self.assertEqual(len(r["curve"]), 6)
            for row in r["curve"]:
                for metric in ("A", "B", "all"):
                    if row[metric] is not None:
                        self.assertTrue(0 <= row[metric] <= 1)
        for n in (10, 100, 1000, 10000):
            for seed in (73100, 73101):
                states = {r["method"]: r["state"] for r in rows if r["n"] == n and r["seed"] == seed}
                self.assertEqual(states["extra"]["optimizer_steps"], states["replay"]["optimizer_steps"])
                self.assertEqual(states["extra"]["optimizer_examples"], states["replay"]["optimizer_examples"])
                self.assertEqual(states["extra"]["optimizer_steps"], 2 * states["transformer"]["optimizer_steps"] - 1)


if __name__ == "__main__":
    unittest.main()
