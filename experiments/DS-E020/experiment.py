"""DS-E020: isolated two-action synthetic world. Python standard library only."""
import argparse
import copy
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path

SEEDS = tuple(range(120000, 120008))
N_A, N_B, N_RETURN, N_PROBE = 2000, 1000, 500, 256
METHODS = ("local", "no_trace", "fixed", "random", "q")


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()


def nested_tuple(x):
    return tuple(map(nested_tuple, x)) if isinstance(x, list) else x


def rules(seed):
    r = random.Random(seed)
    f, h, g = r.randrange(2), r.randrange(2), r.randrange(2)
    return (f, h, g), (f, h, g ^ 1), (f ^ 1, h, g)


class World:
    """Only observations, bounded actions and terminal scalar cross the interface."""
    def __init__(self, rule, seed):
        self.rule = rule
        self.rng = random.Random(seed)

    def start(self):
        self.c = self.rng.randrange(2)
        self.s = None
        return self.c

    def act(self, a):
        if a not in (0, 1):
            raise ValueError("action outside bounds")
        if self.s is None:
            self.s = a ^ self.rule[0]
            return 2 + 2 * self.c + self.s
        first = self.s == (self.c ^ self.rule[1])
        second = a == (self.s ^ self.rule[2])
        self.s = None
        return float(first and second), (first, second)


class Agent:
    """Six anonymous observation bins, two actions. No world or seed information."""
    def __init__(self, method, seed):
        self.method = method
        self.identity = hashlib.sha256(f"life:{seed}".encode()).hexdigest()[:24]
        self.rng = random.Random(seed)
        self.w = [0.0] * 6
        self.q = [[0.0, 0.0] for _ in range(6)]
        self.episodes = 0

    def probability(self, x):
        return 1 / (1 + math.exp(-self.w[x]))

    def choose(self, x, rng, frozen=False):
        if self.method == "random":
            return rng.randrange(2)
        if self.method == "q":
            if not frozen and rng.random() < 0.12:
                return rng.randrange(2)
            a, b = self.q[x]
            return rng.randrange(2) if a == b else int(b > a)
        p = self.probability(x)
        if frozen:
            return rng.randrange(2) if p == 0.5 else int(p > 0.5)
        return int(rng.random() < p)

    def learn(self, x, a, y, b, reward):
        if self.method == "q":
            self.q[y][b] += 0.15 * (reward - self.q[y][b])
            self.q[x][a] += 0.15 * (max(self.q[y]) - self.q[x][a])
        elif self.method in ("local", "no_trace"):
            # Bernoulli log-policy derivatives, with a two-event eligibility trace.
            decay = 0.9 if self.method == "local" else 0.0
            traces = ((x, decay * (a - self.probability(x))),
                      (y, b - self.probability(y)))
            for i, eligibility in traces:
                self.w[i] = max(-6.0, min(6.0, self.w[i] +
                                            0.12 * (reward - 0.5) * eligibility))
        self.episodes += 1

    def state(self):
        return dict(version=1, method=self.method, identity=self.identity,
                    rng=self.rng.getstate(), w=self.w, q=self.q, episodes=self.episodes)

    @classmethod
    def restore(cls, state):
        if state["version"] != 1 or state["method"] not in METHODS:
            raise ValueError("unsupported state")
        obj = cls(state["method"], 0)
        obj.identity = state["identity"]
        obj.rng.setstate(nested_tuple(state["rng"]))
        obj.w, obj.q, obj.episodes = state["w"], state["q"], state["episodes"]
        return obj


def episode(agent, world, probe_rng=None):
    frozen = probe_rng is not None
    rng = probe_rng if frozen else agent.rng
    x = world.start()
    a = agent.choose(x, rng, frozen)
    y = world.act(a)
    b = agent.choose(y, rng, frozen)
    reward, parts = world.act(b)
    if not frozen:
        agent.learn(x, a, y, b, reward)
    return reward, parts


def train(agent, rule, seed, n):
    start = time.process_time()
    world = World(rule, seed)
    blocks = []
    for offset in range(0, n, 100):
        blocks.append(sum(episode(agent, world)[0] for _ in range(min(100, n-offset))))
    return dict(episodes=n, reward=sum(blocks), actions=2*n, reward_per_100=blocks,
                cpu_seconds=time.process_time()-start)


def probe(agent, rule, seed):
    before = digest(agent.state())
    world, rng = World(rule, seed), random.Random(seed + 1)
    rows = [episode(agent, world, rng) for _ in range(N_PROBE)]
    assert digest(agent.state()) == before
    return dict(success=sum(r for r, _ in rows)/N_PROBE,
                first=sum(p[0] for _, p in rows)/N_PROBE,
                second=sum(p[1] for _, p in rows)/N_PROBE,
                episodes=N_PROBE, actions=2*N_PROBE)


def resume_check(agent, rule, seed):
    # Synthetic isolated checkpoint, outside the repository.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.json"
        path.write_text(encode(agent.state()), encoding="utf-8")
        restored = Agent.restore(json.loads(path.read_text(encoding="utf-8")))
        assert digest(restored.state()) == digest(agent.state())
        # Independent copies preserve the live training state.
        original = copy.deepcopy(agent)
        w1, w2 = World(rule, seed), World(rule, seed)
        for _ in range(32):
            assert episode(original, w1) == episode(restored, w2)
        assert digest(original.state()) == digest(restored.state())
        assert w1.rng.getstate() == w2.rng.getstate()
        return dict(pass_resume=True, identity=restored.identity,
                    resumed_episodes=32, state_sha256=digest(restored.state()))


def control(seed):
    a, _, _ = rules(seed)
    agent = Agent("q", seed + 17)
    cost = train(agent, a, seed + 100, N_A)
    return dict(seed=seed, train=cost, probe=probe(agent, a, seed + 200))


def acquisition_life(seed):
    a, b, unrelated = rules(seed)
    rows = {}
    local = None
    for method in METHODS:
        agent = Agent(method, seed + 17)
        acquisition = train(agent, a, seed + 100, N_A)
        after_a = probe(agent, a, seed + 200)
        resume = resume_check(agent, a, seed + 300)
        row = dict(acquisition=acquisition, after_a=after_a, resume=resume)
        if method == "local":
            local = agent
        rows[method] = row
    return dict(seed=seed, methods=rows), local


def followup(seed, agent):
    a, b, unrelated = rules(seed)
    row = {}
    row["b_train"] = train(agent, b, seed + 400, N_B)
    row["after_b_a"] = probe(agent, a, seed + 500)
    row["after_b_b"] = probe(agent, b, seed + 600)
    row["return_train"] = train(agent, a, seed + 700, N_RETURN)
    row["return_a"] = probe(agent, a, seed + 800)
    fresh = Agent(agent.method, seed + 17)
    row["fresh_train"] = train(fresh, b, seed + 400, N_B)
    row["fresh_b"] = probe(fresh, b, seed + 600)
    other = Agent(agent.method, seed + 17)
    row["unrelated_train"] = train(other, unrelated, seed + 100, N_A)
    row["unrelated_b_train"] = train(other, b, seed + 400, N_B)
    row["unrelated_b"] = probe(other, b, seed + 600)
    return row


def self_test():
    for f in range(2):
        for h in range(2):
            for g in range(2):
                for c in range(2):
                    for a in range(2):
                        for b in range(2):
                            w = World((f, h, g), 0)
                            w.rng.randrange = lambda n: c
                            assert w.start() == c
                            assert w.act(a) == 2 + 2*c + (a ^ f)
                            reward, parts = w.act(b)
                            assert reward == float(a == (c ^ h ^ f) and b == (a ^ f ^ g))
                            assert reward == float(all(parts))
    agent = Agent("no_trace", 3)
    agent.learn(0, 1, 2, 1, 1.0)
    assert agent.w[0] == 0 and agent.w[2] > 0
    agent = Agent("fixed", 3)
    train(agent, (0, 1, 0), 7, 10)
    assert not any(agent.w)
    resume_check(agent, (0, 1, 0), 12)
    return "PASS"


def paired(values):
    rng = random.Random(20201224)
    draws = sorted(sum(rng.choice(values) for _ in values) / len(values)
                   for _ in range(2000))
    return dict(mean=sum(values)/len(values), low=draws[49], high=draws[1949],
                by_life=values)


def summarize(rows, gates):
    def score(row, method):
        return row["methods"][method]["after_a"]["success"]
    contrasts = {m: paired([score(r, "local") - score(r, m) for r in rows])
                 for m in ("random", "fixed", "no_trace", "q")}
    if all(gates.values()):
        def f(r, key):
            return r["followup"][key]["success"]
        contrasts.update(
            retention=paired([f(r, "after_b_a") - score(r, "local") for r in rows]),
            return_gain=paired([f(r, "return_a") - f(r, "after_b_a") for r in rows]),
            warm_fresh=paired([f(r, "after_b_b") - f(r, "fresh_b") for r in rows]),
            warm_unrelated=paired([f(r, "after_b_b") - f(r, "unrelated_b") for r in rows]))
    return contrasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "control", "test"), required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "self-test":
        print(self_test())
        return
    start = time.perf_counter()
    cpu = time.process_time()
    if args.mode == "control":
        rows = [control(s) for s in (119990, 119991, 119992)]
        passed = all(r["probe"]["success"] >= 0.90 for r in rows)
        print(encode(dict(control=rows, passed=passed)))
        if not passed:
            sys.exit(1)
        return
    acquired = [acquisition_life(s) for s in SEEDS]
    rows = [row for row, _ in acquired]
    def mean(values):
        return sum(values) / len(values)
    scores = {m: mean([r["methods"][m]["after_a"]["success"] for r in rows])
              for m in METHODS}
    gates = dict(control=scores["q"] >= 0.90,
                 acquisition=scores["local"] >= 0.75,
                 random=scores["local"] - scores["random"] >= 0.25,
                 trace=scores["local"] - scores["no_trace"] >= 0.15)
    if all(gates.values()):
        for (row, agent), seed in zip(acquired, SEEDS):
            row["followup"] = followup(seed, agent)
    result = dict(seeds=SEEDS, lives=rows, scores=scores, gates=gates,
                  contrasts=summarize(rows, gates),
                  resources=dict(cpu_seconds=time.process_time()-cpu,
                                 wall_seconds=time.perf_counter()-start,
                                 energy="NOT_MEASURED"))
    # Windows has no resource module; RSS is supplied by the platform helper.
    result["resources"]["peak_rss_bytes"] = peak_rss()
    if args.out:
        with args.out.open("x", encoding="utf-8") as out:
            out.write(encode(result) + "\n")
    print(encode(dict(scores=scores, gates=gates, resources=result["resources"])))


def peak_rss():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak", "working", "peak_paged", "paged", "peak_nonpaged",
                    "nonpaged", "pagefile", "peak_pagefile")]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error())
        return counters.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


if __name__ == "__main__":
    main()
