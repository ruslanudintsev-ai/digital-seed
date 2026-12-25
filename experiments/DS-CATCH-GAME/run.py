"""Bounded Catch experiment. Run one policy per process."""
import argparse
import copy
import csv
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/DS-LIFE003"))
from learners import Model, Q, RandomPolicy
from game import Catch, HEIGHT, WIDTHS

SEEDS = (910100, 910101, 910102, 910103)
DEV = 910001
PROBES = 256
STAGES = (100, 500, 2000, 10000)
METHODS = {"model": Model, "q": Q, "random": RandomPolicy}


def seed_for(seed, label):
    return int.from_bytes(hashlib.sha256(f"{seed}:{label}".encode()).digest()[:16], "big")


def blocks():
    yield ("A-probe-0", "A", False, PROBES, "A-probe", 0)
    last = 0
    for n in STAGES:
        yield (f"A-train-{n}", "A", True, n-last, "A-train", last)
        yield (f"A-probe-{n}", "A", False, PROBES, "A-probe", 0)
        last = n
    yield ("B-probe-0", "B", False, PROBES, "B-probe", 0)
    yield ("B-train-2000", "B", True, 2000, "B-train", 0)
    yield ("B-probe-2000", "B", False, PROBES, "B-probe", 0)
    yield ("A-return", "A", False, PROBES, "A-probe", 0)


def start(seed, label, index, width):
    rng = random.Random(seed_for(seed, f"start:{label}:{index}"))
    return rng.randrange(width), rng.randrange(width)


def rss_peak():
    if os.name == "nt":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                 "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                 "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        fn = ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        if not fn(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise RuntimeError("memory measurement failed")
        return c.PeakWorkingSetSize
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def limits(cpu_start):
    if time.process_time() - cpu_start > 300:
        raise RuntimeError("300 CPU-second limit")
    if rss_peak() > 512 * 1024**2:
        raise RuntimeError("512 MiB RSS limit")


def verify_lock():
    lock = json.loads((HERE / "lock.json").read_text(encoding="utf-8"))
    for name, expected in lock["sha256_lf"].items():
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"source hash mismatch: {name}")
    return lock


def run(method, output, dev=False):
    verify_lock()
    output.mkdir(parents=True, exist_ok=False)
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    records = []
    with gzip.open(output / "episodes.csv.gz", "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("seed", "block", "index", "ball", "paddle", "actions", "reward"))
        for seed in ((DEV,) if dev else SEEDS):
            policy = METHODS[method](seed_for(seed, "policy"))
            for name, phase, learn, n, label, offset in blocks():
                if dev:
                    n = min(n, 3)
                actor = policy if learn else copy.deepcopy(policy)
                if not learn:
                    actor.rng = random.Random(seed_for(seed, "probe-policy"))
                game = Catch(WIDTHS[phase])
                cpu, wall = time.process_time(), time.perf_counter()
                u0, l0 = actor.updates, actor.lookups
                wins = 0
                for i in range(n):
                    if i % 32 == 0:
                        limits(cpu_start)
                    ball, paddle = start(seed, label, offset+i, game.width)
                    obs = game.reset(ball, paddle)
                    mask = 0
                    for t in range(HEIGHT):
                        action = actor.act(obs, explore=learn)
                        mask |= action << t
                        nxt, reward = game.step(action)
                        if learn:
                            actor.observe(obs, action, reward, nxt)
                        obs = nxt
                    wins += reward
                    writer.writerow((seed, name, i, ball, paddle, mask, reward))
                state_bytes = len(pickle.dumps(policy, protocol=5))
                records.append(dict(seed=seed, block=name, episodes=n, wins=wins,
                                    steps=n*HEIGHT, updates=actor.updates-u0,
                                    lookups=actor.lookups-l0, state_bytes=state_bytes,
                                    cpu_s=time.process_time()-cpu,
                                    wall_s=time.perf_counter()-wall))
                limits(cpu_start)
    result = dict(method=method, dev=dev, python=sys.version, records=records,
                  cpu_s=time.process_time()-cpu_start,
                  wall_s=time.perf_counter()-wall_start, peak_rss_bytes=rss_peak(),
                  trace_sha256=hashlib.sha256((output / "episodes.csv.gz").read_bytes()).hexdigest(),
                  energy="NOT_MEASURED")
    limits(cpu_start)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(method, "complete", round(result["cpu_s"], 3), "CPU s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("dev", "test"))
    p.add_argument("method", choices=METHODS)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.method, args.output, args.mode == "dev")
