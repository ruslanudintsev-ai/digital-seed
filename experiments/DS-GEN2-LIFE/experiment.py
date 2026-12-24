"""Isolated GEN2 passive diagnostic. No evaluator objects enter learner APIs."""
import copy
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
import os
import pickle
import random
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from digital_seed.local_mixture import LocalMixture
from digital_seed.lifelong import peak_working_set
spec = importlib.util.spec_from_file_location("life001", ROOT / "experiments/DS-LIFE001/experiment.py")
life = importlib.util.module_from_spec(spec)
spec.loader.exec_module(life)
CFG = json.loads((HERE / "config.json").read_text(encoding="utf8"))
METHODS = ("shared", "independent", "global", "flat", "decay", "mixture", "factor")
PERMS = tuple(itertools.permutations(range(3)))
PACK = struct.Struct("<12d")


def norm(v):
    s = sum(v)
    return [x / s for x in v]


class Context:
    """Auxiliary causal filter; never receives table predictions."""
    def __init__(self):
        self.b = [1 / 6] * 6
        self.counts = [[[.5] * 3 for _ in range(9)] for _ in PERMS]
        self.updates = 0
        self.cpu_ns = 0

    def observe(self, o):
        s = CFG["context_switch"]
        return norm([((1 - s) * b + s / 6) *
                     (.8 if p[o.z1] == o.z2 else .1)
                     for b, p in zip(self.b, PERMS)])

    def feedback(self, w, x, y, learn):
        likelihood = [r[x][y] / sum(r[x]) for r in self.counts]
        post = norm([a * b for a, b in zip(w, likelihood)])
        if learn:
            for k, v in enumerate(post):
                self.counts[k][x][y] += v
            self.updates += 1
        self.b = post
        return post


class Tables:
    def __init__(self, shared):
        self.shared = shared
        self.context = Context()
        self.local = [[[.0] * 3 for _ in range(9)] for _ in PERMS]
        self.base = [[.0] * 3 for _ in range(9)] if shared else None
        self.updates = 0
        self.trace = None
        self.trace_ns = 0

    def predict(self, o):
        x = 3 * o.a + o.b
        t = time.process_time_ns()
        w = self.context.observe(o)
        self.context.cpu_ns += time.process_time_ns() - t
        rows = []
        for k in range(6):
            r = self.local[k][x]
            if self.shared:
                other = [max(0., self.base[x][j] - r[j]) + .5 for j in range(3)]
                prior = norm(other)
                rows.append(norm([r[j] + CFG["prior_strength"] * prior[j] for j in range(3)]))
            else:
                rows.append(norm([v + .5 for v in r]))
        self.pending = (x, w)
        return [sum(w[k] * rows[k][j] for k in range(6)) for j in range(3)]

    def feedback(self, y, learn=True):
        x, w = self.pending
        t = time.process_time_ns()
        post = self.context.feedback(w, x, y, learn)
        self.context.cpu_ns += time.process_time_ns() - t
        if learn:
            for k, v in enumerate(post):
                self.local[k][x][y] += v
            if self.shared:
                self.base[x][y] += 1
            self.updates += 1
        if self.trace is not None:
            t = time.process_time_ns()
            self.trace(PACK.pack(*(w + post)))
            self.trace_ns += time.process_time_ns() - t
        del self.pending


class Global:
    def __init__(self):
        self.rows = [[.5] * 3 for _ in range(9)]
        self.updates = 0

    def predict(self, o):
        self.x = 3 * o.a + o.b
        return norm(self.rows[self.x])

    def feedback(self, y, learn=True):
        if learn:
            self.rows[self.x][y] += 1
            self.updates += 1
        del self.x


def make(name):
    if name in ("shared", "independent"):
        return Tables(name == "shared")
    if name == "global":
        return Global()
    if name == "mixture":
        return LocalMixture()
    return life.Counts(name)


def observe(m, e, learn):
    p = m.predict(life.obs(e))
    m.feedback(e[4], learn=learn)
    return p


def score(ps):
    return {"n": len(ps), "correct": sum(max(range(3), key=p.__getitem__) == y for p, y in ps),
            "bits_sum": sum(-math.log2(max(p[y], 1e-15)) for p, y in ps)}


def state_bytes(m):
    # Serialized state includes auxiliary context, counters and transient state.
    if isinstance(m, Tables):
        m = copy.copy(m)
        m.trace = None
    return len(pickle.dumps(m.__dict__, protocol=5))


def worlds():
    """Deterministic map allocation, disjoint C maps across all lives."""
    used = set()
    out = {}
    for seed in CFG["dev_seeds"] + CFG["test_seeds"]:
        attempt = 0
        while True:
            s = seed + attempt * 10000000
            maps, cues = life.world(s)
            r = random.Random(s + 7000000)
            independent = list(range(3)) * 3
            r.shuffle(independent)
            unrelated = []
            for _ in range(2):
                v = list(range(3)) * 3
                r.shuffle(v)
                unrelated.append(v)
            candidates = [tuple(maps[2]), tuple(independent)]
            if (len(set(candidates)) == 2 and not any(v in used for v in candidates)
                    and tuple(independent) not in map(tuple, maps)
                    and all(v not in maps for v in unrelated)
                    and unrelated[0] != unrelated[1]):
                break
            attempt += 1
        assert sum(a != c for a, c in zip(maps[0], maps[2])) == 5
        assert sum(a != b for a, b in zip(maps[1], maps[2])) == 4
        used.update(candidates)
        out[seed] = (s, maps, independent, unrelated)
    return out


def streams(seed, world):
    s, maps, independent, unrelated = world
    seq = [life.stream(s, p, n, salt) for p, n, salt in
           zip((0, 1, 0, 2), CFG["blocks"], (100, 101, 102, 103))]
    def replace(events, table, salt):
        r = random.Random(seed * 100003 + salt)
        result = []
        for e in events:
            y = table[3 * e[0] + e[1]]
            if r.random() >= .9:
                y = (y + r.choice((1, 2))) % 3
            result.append((*e[:4], y))
        return result
    other = [replace(seq[i], unrelated[p], 900 + i)
             for i, p in enumerate((0, 1, 0))]
    ci = replace(seq[3], independent, 990)
    assert all(a[:4] == b[:4] for a, b in zip(seq[3], ci))
    return seq, other, ci


class Meter:
    def __init__(self, cpu_limit):
        self.start = 0.0
        self.wall = time.perf_counter()
        self.limit = cpu_limit
        self.peak_state = 0
        self.totals = {}

    def check(self, m=None):
        rss = peak_working_set()
        if rss is None or rss > CFG["rss_limit"] or time.process_time() - self.start >= self.limit:
            raise RuntimeError("resource STOP: RSS unavailable/limit or CPU limit")
        if m is not None:
            n = state_bytes(m)
            self.peak_state = max(self.peak_state, n)
            if n > CFG["state_limit"]:
                raise RuntimeError("state STOP")
        return {"cpu": time.process_time() - self.start,
                "wall": time.perf_counter() - self.wall,
                "rss": rss, "state": state_bytes(m) if m is not None else None}


def run_seq(m, seq, meter, learn=True, kind="learning", static=False):
    start, wall = time.process_time_ns(), time.perf_counter_ns()
    ctx = m.context.cpu_ns if isinstance(m, Tables) else 0
    trace_start = m.trace_ns if isinstance(m, Tables) else 0
    result = []
    for i, e in enumerate(seq):
        if i % 32 == 0:
            meter.check()
        if static:
            if isinstance(m, Tables):
                saved = m.context.b[:]
            elif isinstance(m, LocalMixture):
                saved = (m.belief[:], m.prev)
            elif isinstance(m, life.Counts) and m.name == "factor":
                saved = m.mass[:]
        result.append((observe(m, e, learn), e[4]))
        if static:
            if isinstance(m, Tables):
                m.context.b = saved
            elif isinstance(m, LocalMixture):
                m.belief, m.prev = saved
            elif isinstance(m, life.Counts) and m.name == "factor":
                m.mass = saved
    trace_ns = (m.trace_ns - trace_start) if isinstance(m, Tables) else 0
    elapsed = {"cpu": (time.process_time_ns() - start - trace_ns) / 1e9,
               "trace_cpu": trace_ns / 1e9,
               "wall": (time.perf_counter_ns() - wall) / 1e9,
               "context_cpu": ((m.context.cpu_ns - ctx) / 1e9
                               if isinstance(m, Tables) else None),
               "hands": len(seq), "context_updates": 6 * len(seq)
               if learn and isinstance(m, Tables) else 0}
    meter.totals[kind] = add_cost(meter.totals.get(kind), elapsed)
    return result, elapsed


def add_cost(a, b):
    if a is None:
        return b.copy()
    return {k: (None if a[k] is None or b[k] is None else a[k] + b[k]) for k in a}


def probes(m, seed, meter):
    # Each copy starts at the same checkpoint. Parameters never learn on probes.
    out = {}
    for phase in (0, 1):
        orient = life.stream(seed, phase, CFG["probe_orientation"], 810000 + phase)
        test = life.stream(seed, phase, CFG["probe_size"], 820000 + phase)
        for mode in ("static", "filter", "oriented"):
            clone = copy.deepcopy(m)
            if mode == "oriented":
                run_seq(clone, orient, meter, False, "orientation")
            ps, _ = run_seq(clone, test, meter, False, "probe", static=mode == "static")
            out[f"{phase}:{mode}"] = score(ps)
    return out


def feasibility(s, seq, independent, independent_map):
    maps, cues = life.world(s)
    counts = {}
    for name, target, table in (("A", seq[0], maps[0]), ("B", seq[1], maps[1]),
                                ("C", seq[3], maps[2]), ("independent", independent, independent_map)):
        if table is not None:
            counts[name + "_oracle_correct"] = sum(
                table[3*e[0]+e[1]] == e[4] for e in target)
    for n in (1, 8, 32):
        good = 0.
        for phase, events in zip((0, 1, 2), (seq[0], seq[1], seq[3])):
            likelihood = [sum(math.log(.8 if c[e[2]] == e[3] else .1)
                              for e in events[:n]) for c in cues]
            best = max(likelihood)
            tied = [k for k, v in enumerate(likelihood) if abs(v-best) < 1e-9]
            good += (1 / len(tied)) if phase in tied else 0
        counts[f"cue_oracle_{n}"] = good / 3
    counts["A_C_equal"] = sum(a == c for a, c in zip(maps[0], maps[2]))
    counts["B_C_equal"] = sum(a == c for a, c in zip(maps[1], maps[2]))
    return counts


def run_life(name, seed, world, meter, trace):
    seq, other, ci = streams(seed, world)
    s = world[0]
    m = make(name)
    def attach(obj):
        if isinstance(obj, Tables):
            obj.trace = trace
        return obj
    attach(m)
    checkpoints = {}
    history = None
    for i in range(3):
        _, cost = run_seq(m, seq[i], meter)
        history = add_cost(history, cost)
        checkpoints[str(i)] = {"probes": probes(m, s, meter), "cost": meter.check(m),
                                "learning": history, "updates": m.updates}
    prefix = copy.deepcopy(m)
    unrelated = attach(make(name))
    _, unrelated_cost = run_seq(unrelated, sum(other, []), meter)
    unrelated_state = meter.check(unrelated)
    fresh = attach(make(name))
    results = {}
    for condition, target in (("related", seq[3]), ("independent", ci)):
        results[condition] = {}
        for mode in ("warm", "fresh", "unrelated"):
            model = copy.deepcopy({"warm": prefix, "fresh": fresh,
                                   "unrelated": unrelated}[mode])
            attach(model)
            past = {"warm": history, "fresh": None, "unrelated": unrelated_cost}[mode]
            ps, costs, current = [], {}, None
            for i in range(0, len(target), 32):
                part, cost = run_seq(model, target[i:i+32], meter)
                ps.extend(part)
                current = add_cost(current, cost)
                n = i + 32
                if n in CFG["points"]:
                    costs[str(n)] = {"c": current, "total": add_cost(past, current),
                                     "state": meter.check(model)["state"],
                                     "updates": model.updates}
            results[condition][mode] = {
                "curve": {str(n): score(ps[:n]) for n in CFG["points"]},
                "costs": costs,
                "probes": probes(model, s, meter) if mode == "warm" else None}
    return {"seed": seed, "checkpoints": checkpoints, "unrelated_cost": unrelated_cost,
            "unrelated_state": unrelated_state, "results": results,
            "feasibility": feasibility(s, seq, ci, world[2])}


def worker(name, split, cpu_limit):
    from lock import verify
    verify()
    meter = Meter(cpu_limit)
    out = HERE / f"{split}-{name}.json"
    trace_path = HERE / f"{split}-responsibilities.bin.gz"
    trace_file = None
    count = 0
    def trace(b):
        nonlocal count
        count += 1
        if name == "shared":
            trace_file.write(b)
        elif trace_file.read(PACK.size) != b:
            raise AssertionError(f"context mismatch at event {count}")
    if name in ("shared", "independent"):
        trace_file = gzip.open(trace_path, "wb" if name == "shared" else "rb", compresslevel=6)
    try:
        ws = worlds()
        rows = []
        for seed in CFG[split + "_seeds"]:
            rows.append(run_life(name, seed, ws[seed], meter, trace if trace_file else None))
            out.write_text(json.dumps({"rows": rows, "complete": False}), encoding="utf8")
        if name == "independent" and trace_file.read(1):
            raise AssertionError("extra context trace")
        result = {"rows": rows, "complete": True, "trace_events": count,
                  "cost": meter.check(), "totals": meter.totals, "peak_state": meter.peak_state,
                  "energy": "NOT_MEASURED"}
        out.write_text(json.dumps(result), encoding="utf8")
    finally:
        if trace_file:
            trace_file.close()


if __name__ == "__main__":
    worker(sys.argv[1], sys.argv[2], float(sys.argv[3]))
