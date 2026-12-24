"""Verify the recorded experiment without retraining."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

start = json.loads((here / "execution-start.json").read_text())
end = json.loads((here / "end.json").read_text())
for name, expected in start["inputs"].items():
    assert digest(root / name) == expected, name
assert digest(here / "results.json") == end["results_sha256"]
assert digest(here / "execution-start.json") == end["start_sha256"]
results = json.loads((here / "results.json").read_text())
assert len(results) == 12
for name, rows in results.items():
    observed = {(r["seed"], r["n"], r["stage"]) for r in rows}
    expected = {(s, n, stage) for s in start["seeds"]
                for n in (1, 4, 16, 64, 256) for stage in (0, 2)}
    assert observed == expected and len(rows) == len(expected), name
    assert all(r["rss_peak"] < 2 * 1024**3 for r in rows), name
assert end["wall"] < 300
print("PASS: hashes, complete matched grid, peak RSS and wall budget")
