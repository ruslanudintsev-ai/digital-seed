"""Replay actions and policy decisions using independent Catch dynamics."""
import argparse
import copy
import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import random
import time

from check_game import best, validate
from run import blocks, seed_for, SEEDS, DEV, HEIGHT, WIDTHS, METHODS, verify_lock, limits, rss_peak


def audit(folder):
    begin = time.process_time()
    verify_lock()
    meta = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    path = folder / "episodes.csv.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["trace_sha256"]
    expected = []
    for seed in ((DEV,) if meta["dev"] else SEEDS):
        for name, phase, learn, n, label, offset in blocks():
            expected.append((seed, name, phase, learn, min(n, 3) if meta["dev"] else n,
                             label, offset))
    assert len(expected) == len(meta["records"])
    count = 0
    previous = None
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        for spec, record in zip(expected, meta["records"]):
            seed, name, phase, learn, n, label, offset = spec
            if seed != previous:
                policy = METHODS[meta["method"]](seed_for(seed, "policy"))
                previous = seed
            actor = policy if learn else copy.deepcopy(policy)
            if not learn:
                actor.rng = random.Random(seed_for(seed, "probe-policy"))
            width = WIDTHS[phase]
            wins = 0
            u0, l0 = actor.updates, actor.lookups
            for i in range(n):
                if i % 32 == 0:
                    limits(begin)
                row = next(rows)
                assert (int(row["seed"]), row["block"], int(row["index"])) == (seed, name, i)
                rng = random.Random(seed_for(seed, f"start:{label}:{offset+i}"))
                ball, paddle = rng.randrange(width), rng.randrange(width)
                assert (int(row["ball"]), int(row["paddle"])) == (ball, paddle)
                assert best(width, ball, paddle, HEIGHT) == 1
                mask = int(row["actions"])
                assert 0 <= mask < 2**HEIGHT
                obs = (ball, paddle, 0)
                for t in range(HEIGHT):
                    action = (mask >> t) & 1
                    assert actor.act(obs, explore=learn) == action
                    paddle = min(width-1, max(0, paddle + (1 if action else -1)))
                    reward = int(paddle == ball) if t == HEIGHT-1 else 0
                    nxt = None if t == HEIGHT-1 else (ball, paddle, t+1)
                    if learn:
                        actor.observe(obs, action, reward, nxt)
                    obs = nxt
                assert int(row["reward"]) == reward
                wins += reward
                count += 1
            assert (record["seed"], record["block"], record["episodes"], record["wins"],
                    record["steps"], record["updates"], record["lookups"]) == (
                        seed, name, n, wins, n*HEIGHT, actor.updates-u0, actor.lookups-l0)
            assert record["state_bytes"] == len(pickle.dumps(policy, protocol=5))
        assert next(rows, None) is None
    limits(begin)
    result = dict(method=meta["method"], episodes=count, cpu_s=time.process_time()-begin,
                  peak_rss_bytes=rss_peak(), status="PASS")
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    validate()
    result = audit(args.folder)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
