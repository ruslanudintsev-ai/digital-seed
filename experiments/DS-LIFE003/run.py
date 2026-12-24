"""Execute isolated synthetic lives. Run --help for the preregistered entry point."""
import argparse
import copy
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import struct
import sys
import time

from learners import make_policy
from world import World, Stream, seed_for

HERE = Path(__file__).resolve().parent
RECORD = struct.Struct("<IBBIBB")  # start, action0, reward0, middle, action1, reward1
PHASES = ("A", "B", "A", "C", "A")
CHECKS = (128, 256, 384, 512)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise RuntimeError("GetProcessMemoryInfo failed")
        return c.PeakWorkingSetSize
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


class Trace:
    def __init__(self, folder):
        self.file = gzip.open(folder / "transitions.bin.gz", "wb", compresslevel=6)
        self.index = []
        self.offset = 0

    def write(self, meta, data):
        self.file.write(data)
        self.index.append(dict(meta, offset=self.offset, count=len(data) // RECORD.size,
                               sha256=hashlib.sha256(data).hexdigest()))
        self.offset += len(data)

    def close(self, folder):
        self.file.close()
        with gzip.open(folder / "index.json.gz", "wt", encoding="utf-8") as f:
            json.dump(self.index, f, separators=(",", ":"))


class Session:
    """The full synthetic checkpoint includes policy, environment and both RNGs."""
    def __init__(self, policy, world, seed):
        self.policy, self.world, self.seed = policy, world, seed
        self.stream = None
        self.forced = None
        self.episodes = 0

    def begin(self, phase, label, forced=False):
        self.stream = Stream(self.world, phase, self.seed, label)
        self.forced = random.Random(seed_for(self.seed, "actions:" + label)) if forced else None

    def step(self, learn=True):
        s = self.stream.next()
        a = self.forced.randrange(2) if self.forced else self.policy.act(s, learn)
        m, r = self.world.transition(self.stream.phase, s, a)
        if learn:
            self.policy.observe(s, a, r, m)
        b = self.forced.randrange(2) if self.forced else self.policy.act(m, learn)
        end, t = self.world.transition(self.stream.phase, m, b)
        if end is not None:
            raise AssertionError("expected terminal")
        if learn:
            self.policy.observe(m, b, t, None)
        self.episodes += 1
        return (s, a, r, m, b, t)


class Budget:
    def __init__(self, prior=0.0):
        self.prior = prior
        self.start = time.process_time()
        self.max_state = 0

    def check(self, session=None):
        if session is not None:
            size = len(pickle.dumps(session, protocol=5))
            self.max_state = max(self.max_state, size)
            if size > 64 * 1024**2:
                raise RuntimeError("64 MiB checkpoint limit")
        if self.prior + time.process_time() - self.start > 300:
            raise RuntimeError("300 CPU-second method limit")
        if rss_peak() > 512 * 1024**2:
            raise RuntimeError("512 MiB peak RSS limit")


def rollout(session, n, trace, meta, budget, learn=True, reset_probe=False):
    if reset_probe:
        session = copy.deepcopy(session)
        session.policy.rng = random.Random(seed_for(session.seed, "probe-policy"))
    cpu, wall = time.process_time(), time.perf_counter()
    u0, l0 = session.policy.updates, session.policy.lookups
    data = bytearray()
    rewards = paths = 0
    for i in range(n):
        if i % 128 == 0:
            budget.check()
        row = session.step(learn)
        data.extend(RECORD.pack(*row))
        rewards += row[-1]
        paths += session.world.good_path(session.stream.phase, row[0], row[1])
    trace.write(meta, data)
    budget.check(session)
    return dict(n=n, reward=rewards / n, path=paths / n, steps=2*n,
                updates=session.policy.updates-u0, lookups=session.policy.lookups-l0,
                cpu=time.process_time()-cpu, wall=time.perf_counter()-wall)


def run_life(seed, method, trace, budget, diagnostic=False):
    target = World(seed)
    other = World(seed_for(seed, "unrelated-world"), target.symbols)
    pseed = seed_for(seed, "policy")
    results = {}

    for regime in (("active",) if diagnostic else ("active", "common")):
        forced = regime == "common"
        base = dict(seed=seed, method=method, regime=regime)
        def run(s, phase, label, n, name, learn=True, probe=False):
            s.begin(phase, label, forced and learn)
            meta = dict(base, stream=name, phase=phase, order=label,
                        learn=learn, forced=forced and learn)
            return rollout(s, n, trace, meta, budget, learn, probe)

        def probe(s, phase, label, name):
            # Clone after setting the probe stream. The life itself is untouched.
            temp = copy.deepcopy(s)
            temp.begin(phase, label)
            meta = dict(base, stream=name, phase=phase, order=label, learn=False, forced=False)
            return rollout(temp, 256, trace, meta, budget, False, True)

        warm = Session(make_policy(method, pseed), target, seed)
        record = {}
        life_cpu, life_wall = time.process_time(), time.perf_counter()
        for i in range(3):
            record[f"phase{i}"] = run(warm, PHASES[i], f"phase{i}", 512, f"warm/phase{i}")
        for phase in "AB":
            record[f"pre_{phase}"] = probe(warm, phase, "probe:"+phase, f"warm/pre_{phase}")
        before_c_cpu = time.process_time()-life_cpu
        before_c_wall = time.perf_counter()-life_wall
        record["pre_cost"] = dict(cpu=before_c_cpu, wall=before_c_wall)
        snapshot = copy.deepcopy(warm)

        unrelated = None
        if not diagnostic:
            unrelated = Session(make_policy(method, pseed), other, seed)
            for i in range(3):
                run(unrelated, PHASES[i], f"phase{i}", 512, f"unrelated/history{i}")
            # Same observation alphabet, independently generated consequences.
            unrelated.world = target

        for phase in ("C", "I"):
            branch_cpu, branch_wall = time.process_time(), time.perf_counter()
            branch = copy.deepcopy(snapshot)
            branch_record = {}
            for j, stop in enumerate(CHECKS):
                # Preserve the same stream and its unfinished shuffled bag across chunks.
                if j == 0:
                    branch.begin(phase, "phase3", forced)
                meta = dict(base, stream=f"warm/{phase}/train{stop}", phase=phase,
                            order="phase3", learn=True, forced=forced)
                r = rollout(branch, 128, trace, meta, budget)
                branch_record[f"train{stop}"] = r
                pr = probe(branch, phase, "probe:"+phase, f"warm/{phase}/probe{stop}")
                branch_record[f"probe{stop}"] = pr
                branch_record[f"cumulative{stop}"] = dict(
                    cpu=before_c_cpu + time.process_time()-branch_cpu,
                    wall=before_c_wall + time.perf_counter()-branch_wall)
            for p in "AB":
                branch_record[f"post_{p}"] = probe(branch, p, "probe:"+p, f"warm/{phase}/post_{p}")
            branch_record["return_A"] = run(branch, "A", "phase4", 512, f"warm/{phase}/return_A")
            record[f"warm_{phase}"] = branch_record
            if diagnostic:
                continue
            for condition in ("fresh", "unrelated"):
                control = (Session(make_policy(method, pseed), target, seed)
                           if condition == "fresh" else copy.deepcopy(unrelated))
                control.begin(phase, "phase3", forced)
                cr = {}
                for stop in CHECKS:
                    meta = dict(base, stream=f"{condition}/{phase}/train{stop}", phase=phase,
                                order="phase3", learn=True, forced=forced)
                    cr[f"train{stop}"] = rollout(control, 128, trace, meta, budget)
                    cr[f"probe{stop}"] = probe(control, phase, "probe:"+phase,
                                              f"{condition}/{phase}/probe{stop}")
                record[f"{condition}_{phase}"] = cr
        results[regime] = record
    return results


def validate_world(seed):
    w = World(seed)
    for phase in "ABCI":
        mids = w.mids[phase]
        assert len(set(mids)) == 4
        assert sorted(sum(w.reward[m]) for m in mids) == [0, 0, 1, 1]
        for start, pair in w.maps[phase].items():
            assert pair[0] != pair[1]
            assert sum(w.good_path(phase, start, a) for a in range(2)) == 1
            for a in range(2):
                m, r = w.transition(phase, start, a)
                assert r == 0
                assert w.transition(phase, m, 0)[0] is None
    assert set(w.mids["C"]).isdisjoint(w.mids["I"])
    assert w.mids["A"] == w.mids["B"] == w.mids["C"]


def oracle(seed, trace, budget):
    """Evaluator-only feasibility check, never used to choose learner actions."""
    w = World(seed)
    out = {}
    for phase in "ABCI":
        stream = Stream(w, phase, seed, "oracle:" + phase)
        data = bytearray()
        for _ in range(512):
            s = stream.next()
            a = next(a for a in range(2) if w.good_path(phase, s, a))
            m, r = w.transition(phase, s, a)
            b = w.reward[m].index(1)
            _, t = w.transition(phase, m, b)
            assert r == 0 and t == 1
            data.extend(RECORD.pack(s, a, r, m, b, t))
        trace.write(dict(seed=seed, method="oracle", regime="evaluator",
                         stream=phase, phase=phase, order="oracle:"+phase,
                         learn=False, forced=False), data)
        budget.check()
        out[phase] = dict(n=512, reward=1.0, path=1.0, steps=1024)
    return out


def restart_check():
    import tempfile
    with tempfile.TemporaryDirectory(prefix="life003-synthetic-") as d:
        for method in ("q", "model"):
            s = Session(make_policy(method, 123), World(456), 789)
            s.begin("A", "restart")
            for _ in range(37):
                s.step()
            path = Path(d) / "synthetic.pkl"
            tmp = Path(d) / "pending.pkl"
            tmp.write_bytes(pickle.dumps(s, protocol=5))
            os.replace(tmp, path)
            restored = pickle.loads(path.read_bytes())
            assert [s.step() for _ in range(512)] == [restored.step() for _ in range(512)]
            assert pickle.dumps(s, protocol=5) == pickle.dumps(restored, protocol=5)


def verify_lock():
    lock = json.loads((HERE / "preregistration.json").read_text(encoding="utf-8"))
    for name, digest in lock["sha256"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("preregistered file changed: " + name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("dev", "test"))
    args = ap.parse_args()
    verify_lock()
    if args.split == "test":
        if not (HERE / "dev" / "complete.json").exists():
            raise RuntimeError("complete dev first")
        import subprocess
        # The committed lock must precede opening the test split.
        subprocess.run(["git", "ls-files", "--error-unmatch", str(HERE / "preregistration.json")],
                       cwd=HERE, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", str(HERE / "preregistration.json")],
                       cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    folder = HERE / args.split
    folder.mkdir(exist_ok=False)
    prior = {}
    if args.split == "test":
        prior = json.loads((HERE / "dev" / "complete.json").read_text(encoding="utf-8"))["cpu_by_method"]
    else:
        # Conservative charge for the failed Windows RSS call in dev-attempt1.
        prior = {"oracle": 1.0}
    seeds = range(730000, 730004) if args.split == "dev" else range(731000, 731016)
    totals = {m: prior.get(m, 0.0) for m in ("q", "model", "nearest", "random", "oracle")}
    budgets = {m: Budget(totals[m]) for m in totals}
    trace = Trace(folder)
    rows = []
    try:
        restart_check()
        for i, seed in enumerate(seeds):
            validate_world(seed)
            b = budgets["oracle"]
            b.prior, b.start = totals["oracle"], time.process_time()
            result = oracle(seed, trace, b)
            totals["oracle"] += time.process_time()-b.start
            rows.append(dict(seed=seed, method="oracle", results=result))
            order = ("q", "model") if i % 2 == 0 else ("model", "q")
            for method in (*order, "nearest", "random"):
                b = budgets[method]
                start = time.process_time()
                b.prior, b.start = totals[method], start
                result = run_life(seed, method, trace, b, method in ("nearest", "random"))
                totals[method] += time.process_time()-start
                # Reset the accounting origin without charging other methods' time.
                b.prior = totals[method]
                b.start = time.process_time()
                b.check()
                rows.append(dict(seed=seed, method=method, results=result))
        dump(folder / "complete.json", dict(cpu_by_method=totals,
             max_state_bytes={m: b.max_state for m, b in budgets.items()},
             peak_rss_bytes=rss_peak(), lives=len(seeds), energy="NOT_MEASURED"))
    except BaseException as exc:
        dump(folder / "failure.json", dict(error=repr(exc), completed=len(rows)))
        raise
    finally:
        trace.close(folder)
        dump(folder / "lives.json", rows)


if __name__ == "__main__":
    main()
