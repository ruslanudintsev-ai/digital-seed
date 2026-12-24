"""DS-E023: isolated deterministic one-step outcome learning."""
import argparse
import collections
import hashlib
import json
import os
import random
import statistics
import subprocess
import tempfile
import time
import tracemalloc
from pathlib import Path

N = 4
SEEDS = tuple(range(230100, 230112))
DEV = 230001
ROOT = Path(__file__).resolve().parent


def world(seed):
    rng = random.Random(seed)
    p, q, r = [rng.sample(range(N), N) for _ in range(3)]
    base = rng.randrange(N)
    def outcome(x, y, a):
        return (base + p[x] + q[y] + r[a]) % N
    return outcome


def exposure(seed):
    # Fixed, balanced anchor slices. No reward is emitted.
    keys = [(0, 0, 0)] + [(i, 0, 0) for i in range(1, N)]
    keys += [(0, i, 0) for i in range(1, N)]
    keys += [(0, 0, i) for i in range(1, N)]
    stream = keys * 8
    random.Random(seed ^ 710).shuffle(stream)
    return stream


class Counts:
    def __init__(self):
        self.counts = {}
        self.updates = 0

    def update(self, key, value):
        row = self.counts.setdefault(tuple(key), [0] * N)
        row[value] += 1
        self.updates += 1

    def dist(self, key):
        row = self.counts.get(tuple(key), [0] * N)
        total = sum(row)
        return [v / total for v in row] if total else [1 / N] * N

    def state(self):
        return {"updates": self.updates, "rows": [[list(k), v] for k, v in sorted(self.counts.items())]}

    @classmethod
    def restore(cls, state):
        obj = cls()
        obj.updates = state["updates"]
        obj.counts = {tuple(k): v for k, v in state["rows"]}
        return obj


class Factor(Counts):
    """Local count updates on anchor slices, with modular composition prior."""
    def predict(self, x, y, a):
        keys = [(0, 0, 0), (x, 0, 0), (0, y, 0), (0, 0, a)]
        ds = [self.dist(k) for k in keys]
        # Missing slices remain uncertain. Convolve independent categorical beliefs.
        out = [0.0] * N
        for b in range(N):
            for u in range(N):
                for v in range(N):
                    for w in range(N):
                        out[(u + v + w - 2 * b) % N] += ds[0][b] * ds[1][u] * ds[2][v] * ds[3][w]
        return out


class Table(Counts):
    def predict(self, x, y, a):
        return self.dist((x, y, a))


class NoAction(Counts):
    def update(self, key, value):
        super().update(key[:2], value)

    def predict(self, x, y, a):
        return self.dist((x, y))


class Habit:
    """Reward-only Q with zero initialization and no exploration rewards."""
    def __init__(self):
        self.q = {}
        self.updates = 0

    def update(self, x, y, a, reward):
        key = (x, y, a)
        self.q[key] = self.q.get(key, 0.0) + 0.5 * (reward - self.q.get(key, 0.0))
        self.updates += 1

    def scores(self, x, y, goal):
        return [self.q.get((x, y, a), 0.0) for a in range(N)]

    def state(self):
        return {"updates": self.updates, "rows": [[list(k), v] for k, v in sorted(self.q.items())]}


def winners(scores):
    best = max(scores)
    return [i for i, v in enumerate(scores) if abs(v - best) < 1e-10]


def evaluate(model, outcome):
    pred = []
    goal_scores = [[], [], []]
    for x in range(1, N):
        for y in range(1, N):
            if not isinstance(model, Habit):
                for a in range(N):
                    top = winners(model.predict(x, y, a))
                    pred.append(float(outcome(x, y, a) in top) / len(top))
            for j, goal in enumerate((0, 1, 0)):
                scores = model.scores(x, y, goal) if isinstance(model, Habit) else [
                    model.predict(x, y, a)[goal] for a in range(N)]
                top = winners(scores)
                goal_scores[j].append(sum(outcome(x, y, a) == goal for a in top) / len(top))
    return {"prediction": statistics.mean(pred) if pred else None,
            "goals": [statistics.mean(v) for v in goal_scores]}


def run_world(seed):
    outcome = world(seed)
    models = {"factor": Factor(), "table": Table(), "no_action": NoAction(),
              "shuffled": Factor(), "fresh": Factor(), "unrelated": Factor(), "habit": Habit()}
    stream = exposure(seed)
    # Only shuffle action labels on the action slice; retain its outcome marginal.
    labels = list(range(1, N)) * 8
    random.Random(seed ^ 982).shuffle(labels)
    cursor = 0
    other = world(seed + 500000)
    for x, y, a in stream:
        z = outcome(x, y, a)
        for name in ("factor", "table", "no_action"):
            models[name].update((x, y, a), z)
        sa = a
        if x == y == 0 and a != 0:
            sa = labels[cursor]
            cursor += 1
        models["shuffled"].update((x, y, sa), z)
        models["unrelated"].update((x, y, a), other(x, y, a))
        models["habit"].update(x, y, a, 0.0)
    # Disk round trip uses only synthetic isolated state.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        path.write_text(json.dumps(models["factor"].state()), encoding="utf-8")
        restored = Factor.restore(json.loads(path.read_text(encoding="utf-8")))
        assert restored.state() == models["factor"].state()
        assert evaluate(restored, outcome) == evaluate(models["factor"], outcome)
        checkpoint_bytes = path.stat().st_size
    result = {}
    for name, model in models.items():
        before = json.dumps(model.state(), sort_keys=True)
        metrics = evaluate(model, outcome)
        assert before == json.dumps(model.state(), sort_keys=True)
        metrics["state_bytes"] = len(before.encode())
        metrics["updates"] = model.updates
        result[name] = metrics
    return {"seed": seed, "models": result, "checkpoint_bytes": checkpoint_bytes,
            "oracle": 1.0, "chance": 1 / N}


def interval(values):
    rng = random.Random(230099)
    samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [samples[49], samples[1949]]


def summarize(rows):
    names = rows[0]["models"].keys()
    summary = {}
    for name in names:
        ms = [r["models"][name] for r in rows]
        summary[name] = {"prediction": None if ms[0]["prediction"] is None else statistics.mean(m["prediction"] for m in ms),
                         "goals": [statistics.mean(m["goals"][i] for m in ms) for i in range(3)],
                         "state_bytes": statistics.mean(m["state_bytes"] for m in ms)}
    differences = {}
    for name in ("table", "no_action", "shuffled", "fresh", "unrelated", "habit"):
        for metric in ("prediction", "goal"):
            if metric == "prediction" and name == "habit":
                continue
            def value(m):
                return m["prediction"] if metric == "prediction" else m["goals"][1]
            ds = [value(r["models"]["factor"]) - value(r["models"][name]) for r in rows]
            differences[name + "_" + metric] = {"mean": statistics.mean(ds), "ci95": interval(ds)}
    passed = all(differences[n + "_" + m]["mean"] >= 0.20 and
                 differences[n + "_" + m]["ci95"][0] > 0
                 for n, m in (("no_action", "prediction"), ("shuffled", "prediction"),
                              ("fresh", "goal"), ("unrelated", "goal"), ("habit", "goal")))
    return {"models": summary, "paired_differences": differences, "criterion_pass": passed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        row = run_world(DEV)
        assert row["models"]["factor"]["prediction"] == 1
        assert row["models"]["factor"]["goals"] == [1, 1, 1]
        assert row["models"]["table"]["prediction"] == 0.25
        print("DEV PASS")
        return
    if not args.run:
        parser.error("choose --self-test or --run")
    protocol = (ROOT / "PROTOCOL.md").read_text(encoding="utf-8")
    digest = hashlib.sha256(Path(__file__).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest()
    if digest not in protocol:
        raise SystemExit("Code hash missing from protocol")
    committed = subprocess.check_output(["git", "show", "HEAD:experiments/DS-E023/experiment.py"])
    if hashlib.sha256(committed).hexdigest() != digest:
        raise SystemExit("Commit protocol and code before running")
    committed_protocol = subprocess.check_output(["git", "show", "HEAD:experiments/DS-E023/PROTOCOL.md"])
    if committed_protocol.replace(bytes([13, 10]), bytes([10])) != (ROOT / "PROTOCOL.md").read_bytes().replace(bytes([13, 10]), bytes([10])):
        raise SystemExit("Protocol must be committed before running")
    tracemalloc.start()
    cpu, wall = time.process_time(), time.perf_counter()
    rows = []
    for seed in SEEDS:
        if time.process_time() - cpu > 300:
            raise SystemExit("CPU budget exceeded")
        rows.append(run_world(seed))
    peak = tracemalloc.get_traced_memory()[1]
    if peak > 512 * 1024**2 or time.process_time() - cpu > 300:
        raise SystemExit("Resource budget exceeded")
    data = {"worlds": rows, "summary": summarize(rows), "resources": {
        "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.perf_counter() - wall,
        "peak_traced_python_bytes": peak, "energy": "NOT_MEASURED"}}
    (ROOT / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    main()
