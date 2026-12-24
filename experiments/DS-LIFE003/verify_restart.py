"""Cross-process checkpoint verification on synthetic, non-benchmark seeds."""
import argparse
from pathlib import Path
import os
import pickle
import subprocess
import sys
import tempfile

from learners import make_policy
from run import Session
from world import World


def advance(session):
    return [session.step() for _ in range(512)]


def snapshot(session):
    p, s = session.policy, session.stream
    return (session.episodes, vars(session.world), vars(p) | {"rng": p.rng.getstate()},
            s.phase, s.bag, s.position, s.rng.getstate(),
            session.forced.getstate() if session.forced else None)


def check():
    with tempfile.TemporaryDirectory(prefix="life003-restart-") as d:
        folder = Path(d)
        for method in ("q", "model"):
            for forced in (False, True):
                s = Session(make_policy(method, 123), World(456), 789)
                s.begin("A", "restart-cross-process", forced)
                for _ in range(37):
                    s.step()
                tmp = folder / "pending"
                checkpoint = folder / "synthetic.pkl"
                tmp.write_bytes(pickle.dumps(s, protocol=5))
                os.replace(tmp, checkpoint)
                subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                "--resume", str(checkpoint)], check=True)
                rows, restored = pickle.loads((folder / "continued.pkl").read_bytes())
                assert advance(s) == rows
                assert snapshot(s) == snapshot(restored)
    print("PASS: Q/model, active/forced, 512 exact steps after disk restart")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    if args.resume:
        s = pickle.loads(args.resume.read_bytes())
        (args.resume.parent / "continued.pkl").write_bytes(
            pickle.dumps((advance(s), s), protocol=5))
    else:
        check()
