"""Post-run read-only integrity audit. This is not an independent POPPER review."""
import gzip
import hashlib
import json
import random
import struct
from pathlib import Path
from lock import verify

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def main():
    verify()
    summary = read("test-summary.json")
    raw = {n: read(f"test-{n}.json") for n in ("shared", "independent", "global",
                                               "flat", "decay", "mixture", "factor")}
    def values(name, condition, mode):
        return [r["results"][condition][mode]["curve"]["128"]["correct"] / 128
                for r in raw[name]["rows"]]
    def check(label, a, b):
        diffs = [x-y for x, y in zip(a, b)]
        rng = random.Random(954999)
        samples = sorted(sum(diffs[rng.randrange(16)] for _ in range(16)) / 16
                         for _ in range(10000))
        expected = summary["contrasts"][label]
        assert abs(sum(diffs)/16 - expected["mean"]) < 1e-12
        assert abs(samples[250] - expected["low"]) < 1e-12
        assert abs(samples[9750] - expected["high"]) < 1e-12
    warm = values("shared", "related", "warm")
    check("warm-fresh", warm, values("shared", "related", "fresh"))
    check("warm-unrelated", warm, values("shared", "related", "unrelated"))
    check("shared-independent", warm, values("independent", "related", "warm"))
    check("independent_C_warm-fresh", values("shared", "independent", "warm"),
          values("shared", "independent", "fresh"))
    check("shared-best_simple", warm, values(summary["best_simple"], "related", "warm"))
    for split in ("dev", "test"):
        n, worst, h = 0, 0., hashlib.sha256()
        with gzip.open(HERE / f"{split}-responsibilities.bin.gz", "rb") as stream:
            while block := stream.read(96):
                assert len(block) == 96
                h.update(block)
                v = struct.unpack("<12d", block)
                worst = max(worst, abs(sum(v[:6])-1), abs(sum(v[6:])-1))
                assert min(v) >= 0
                n += 1
        assert n == read(f"{split}-shared.json")["trace_events"]
        assert n == read(f"{split}-independent.json")["trace_events"]
        assert worst < 1e-12
        print(split, "trace", n, h.hexdigest())
    for name in raw:
        dev = read(f"dev-{name}.json")
        test = raw[name]
        assert dev["complete"] and test["complete"]
        assert 10 + dev["cost"]["cpu"] + test["cost"]["cpu"] < 300
        assert max(dev["cost"]["rss"], test["cost"]["rss"]) <= 512 * 1024**2
        assert max(dev["peak_state"], test["peak_state"]) <= 64 * 1024**2
    print("PASS: hashes, primary contrasts, trace integrity and budgets")


if __name__ == "__main__":
    main()
