"""DS-E014-D: online categorical interactions; evaluator owns all world information."""
import argparse
import copy
import importlib.util
import json
import math
import pickle
import random
import statistics
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from digital_seed.local_mixture import LocalMixture
from digital_seed.lifelong import peak_working_set

spec = importlib.util.spec_from_file_location("e014a", ROOT / "experiments/DS-E014-A/experiment.py")
worlds = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = worlds
spec.loader.exec_module(worlds)
DEV = (61000, 61001)
TEST = tuple(range(62000, 62012))
METHODS = ("local", "linear", "interaction", "oracle", "uniform", "majority")
POINTS = (0, 32, 128, 512, 1024)


def softmax(logits):
    e = [math.exp(v - max(logits)) for v in logits]
    return [v / sum(e) for v in e]


class Linear:
    """Independent categorical main effects, online softmax SGD."""
    def __init__(self):
        self.bias = [0.0] * 3
        self.tables = [[[0.0] * 3 for _ in range(3)] for _ in range(4)]
        self.updates = 0
        self.pending = None

    def logits(self, obs):
        ids = (obs.a, obs.b, obs.z1, obs.z2)
        return [self.bias[y] + sum(t[i][y] for t, i in zip(self.tables, ids))
                for y in range(3)]

    def predict(self, obs):
        if self.pending is not None:
            raise ValueError("feedback required")
        self.pending = obs
        return softmax(self.logits(obs))

    def update(self, obs, error):
        for y in range(3):
            self.bias[y] += 0.04 * error[y]
        for table, i in zip(self.tables, (obs.a, obs.b, obs.z1, obs.z2)):
            for y in range(3):
                table[i][y] += 0.04 * (error[y] - 0.001 * table[i][y])

    def feedback(self, y, learn=True):
        if self.pending is None:
            raise ValueError("prediction required")
        if learn and y is not None:
            obs = self.pending
            p = softmax(self.logits(obs))
            self.update(obs, [float(i == y) - p[i] for i in range(3)])
            self.updates += 1
        self.pending = None


class Interaction(Linear):
    """CP interaction of a, b, observed cue conjunction and outcome."""
    RANK = 12

    def __init__(self):
        super().__init__()
        # Deterministic asymmetric initialization, independent of world seeds.
        def table(n, field, scale):
            return [[scale * math.sin((field * 101 + i * 17 + k * 7 + 1) * 1.618)
                     for k in range(self.RANK)] for i in range(n)]
        self.factors = [table(n, f + 1, 0.8) for f, n in enumerate((3, 3, 9))]
        self.output = table(3, 4, 0.1)

    def rows(self, obs):
        return [self.factors[0][obs.a], self.factors[1][obs.b],
                self.factors[2][3 * obs.z1 + obs.z2]]

    def logits(self, obs):
        base = super().logits(obs)
        rows = self.rows(obs)
        scale = 1 / math.sqrt(self.RANK)
        return [base[y] + scale * sum(rows[0][k] * rows[1][k] * rows[2][k] *
                                      self.output[y][k] for k in range(self.RANK))
                for y in range(3)]

    def update(self, obs, error):
        super().update(obs, error)
        rows = self.rows(obs)
        scale = 0.12 / math.sqrt(self.RANK)
        for k in range(self.RANK):
            a, b, c = (row[k] for row in rows)
            out = [self.output[y][k] for y in range(3)]
            g = sum(error[y] * out[y] for y in range(3))
            for row, derivative in zip(rows, (b * c, a * c, a * b)):
                row[k] += scale * g * derivative - 0.00012 * row[k]
            for y in range(3):
                self.output[y][k] += scale * error[y] * a * b * c - 0.00012 * out[y]


class Simple:
    def __init__(self, majority=False):
        self.majority = majority
        self.counts = [1, 1, 1]
        self.updates = 0

    def predict(self, obs):
        return ([v / sum(self.counts) for v in self.counts]
                if self.majority else [1 / 3] * 3)

    def feedback(self, obs, y, reward=None, learn=True):
        if learn and y is not None and self.majority:
            self.counts[y] += 1
            self.updates += 1


def factory(name):
    return {"local": LocalMixture, "linear": Linear, "interaction": Interaction,
            "oracle": lambda: worlds.CueStats(factor=True), "uniform": Simple,
            "majority": lambda: Simple(True)}[name]()


def finish(m, obs, y, learn):
    if isinstance(m, LocalMixture):
        if y is None:
            x, _, _, weights, _ = m.pending
            m.belief, m.prev, m.pending = weights, x, None
        else:
            m.feedback(y, learn)
    elif isinstance(m, Linear):
        m.feedback(y, learn)
    else:
        m.feedback(obs, y, None, learn)


def run(m, trials, learn=True, labels=True):
    hits, losses, totals, correct = 0, 0.0, [0] * 3, [0] * 3
    for t in trials:
        p = m.predict(t.obs)
        action = max(range(3), key=p.__getitem__)
        hits += action == t.outcome
        totals[t.outcome] += 1
        correct[t.outcome] += action == t.outcome
        losses -= math.log(max(p[t.outcome], 1e-15))
        finish(m, t.obs, t.outcome if labels else None, learn)
    return dict(accuracy=hits / len(trials), log_loss=losses / len(trials),
                balanced_accuracy=statistics.fmean(c / n for c, n in zip(correct, totals) if n),
                class_counts=totals)


def stream(seed):
    a, b, c = worlds.World("A", 2 * seed), worlds.World("B", 2 * seed + 1), worlds.World("C", seed)
    prior = [a.step() for _ in range(512)] + [b.step() for _ in range(512)]
    training, probes = [], {}
    for step in range(2049):
        if step in (*POINTS, 2048):
            fork = copy.deepcopy(c)
            fork.rng = random.Random(seed ^ (step << 20) ^ 0xD0D0)
            probes[step] = [fork.step(held=True) for _ in range(192)]
        if step < 2048:
            training.append(c.step())
    returns = {}
    for name, world in (("A", a), ("B", b)):
        fork = copy.deepcopy(world)
        fork.rng = random.Random(seed ^ (ord(name) << 16))
        returns[name] = [fork.step(seed % 3) for _ in range(96)]
    return prior, training, probes, returns


def snapshot(m):
    state = m.state() if isinstance(m, LocalMixture) else m.__dict__
    return dict(bytes=len(pickle.dumps(state, protocol=5)),
                updates=getattr(m, "updates", None))


def retention(m, trials, name):
    clone = copy.deepcopy(m)
    run(clone, trials[:32], learn=False)
    frozen = run(clone, trials[32:], learn=False, labels=False)
    online = run(copy.deepcopy(m), trials[:32])
    fresh = run(factory(name), trials[:32])
    return dict(frozen=frozen, return32=online, fresh32=fresh)


def evaluate(name, seed):
    prior, train, probes, returns = stream(seed)
    warm, fresh = factory(name), factory(name)
    run(warm, prior)
    before = {f: retention(warm, ts, name) for f, ts in returns.items()}
    curves, acquisition, states = {}, {}, {}
    for branch, model, limit in (("warm", warm, 1024), ("fresh", fresh, 2048)):
        curves[branch], acquisition[branch] = {}, {}
        prev = 0
        # Keep per-step scores for the first 32 and all 1024 training events.
        train_scores = []
        for point in (*POINTS, 2048):
            if point > limit:
                break
            for t in train[prev:point]:
                p = model.predict(t.obs)
                train_scores.append((int(max(range(3), key=p.__getitem__) == t.outcome),
                                     -math.log(max(p[t.outcome], 1e-15))))
                finish(model, t.obs, t.outcome, True)
            curves[branch][str(point)] = run(copy.deepcopy(model), probes[point],
                                             learn=False, labels=False)
            if point == 1024:
                states[branch] = snapshot(model)
                if branch == "warm":
                    after = {f: retention(model, ts, name) for f, ts in returns.items()}
            prev = point
        acquisition[branch] = {
            str(n): dict(accuracy=statistics.fmean(s[0] for s in train_scores[:n]),
                         log_loss=statistics.fmean(s[1] for s in train_scores[:n]))
            for n in (32, 1024)}
    return dict(curves=curves, acquisition=acquisition, before=before, after=after, state=states)


def interval(a, b):
    delta = [x - y for x, y in zip(a, b)]
    r = random.Random(913)
    draws = sorted(statistics.fmean(r.choices(delta, k=len(delta))) for _ in range(2000))
    return dict(delta=statistics.fmean(delta), ci95=[draws[50], draws[1950]])


def summarize(results):
    summary = {}
    for name, result in results.items():
        lives = result["lives"]
        def avg(fn):
            return statistics.fmean(fn(l) for l in lives)
        def contrast(fn, gn):
            return interval([fn(l) for l in lives], [gn(l) for l in lives])
        curves = {}
        for branch in ("warm", "fresh"):
            curves[branch] = {str(p): {k: avg(lambda l: l["curves"][branch][str(p)][k])
                                     for k in ("accuracy", "balanced_accuracy", "log_loss")}
                              for p in (*POINTS, 2048) if str(p) in lives[0]["curves"][branch]}
        retention_summary = {}
        for f in "AB":
            retention_summary[f] = dict(
                frozen_before=avg(lambda l: l["before"][f]["frozen"]["accuracy"]),
                frozen_after=avg(lambda l: l["after"][f]["frozen"]["accuracy"]),
                change=contrast(lambda l: l["after"][f]["frozen"]["accuracy"],
                                lambda l: l["before"][f]["frozen"]["accuracy"]),
                return_gain=contrast(lambda l: l["after"][f]["return32"]["accuracy"],
                                     lambda l: l["after"][f]["fresh32"]["accuracy"]))
        summary[name] = dict(curves=curves, retention=retention_summary,
            acquisition={b: {n: {k: avg(lambda l: l["acquisition"][b][n][k])
                                   for k in ("accuracy", "log_loss")} for n in ("32", "1024")}
                         for b in ("warm", "fresh")},
            warm_minus_fresh=contrast(lambda l: l["curves"]["warm"]["1024"]["accuracy"],
                                      lambda l: l["curves"]["fresh"]["1024"]["accuracy"]),
            early_warm_minus_fresh=contrast(
                lambda l: (l["curves"]["warm"]["0"]["accuracy"] + l["curves"]["warm"]["32"]["accuracy"]) / 2,
                lambda l: (l["curves"]["fresh"]["0"]["accuracy"] + l["curves"]["fresh"]["32"]["accuracy"]) / 2),
            equal_total=contrast(lambda l: l["curves"]["warm"]["1024"]["accuracy"],
                                 lambda l: l["curves"]["fresh"]["2048"]["accuracy"]),
            state={b: dict(bytes=avg(lambda l: l["state"][b]["bytes"]),
                updates=(avg(lambda l: l["state"][b]["updates"])
                         if lives[0]["state"][b]["updates"] is not None else None))
                   for b in ("warm", "fresh")})
    inter = results["interaction"]["lives"]
    comparisons = {}
    for other in ("linear", "local", "uniform", "majority", "oracle"):
        rows = results[other]["lives"]
        comparisons[other] = {k: interval(
            [l["curves"]["fresh"]["1024"][k] for l in inter],
            [l["curves"]["fresh"]["1024"][k] for l in rows])
            for k in ("accuracy", "balanced_accuracy", "log_loss")}
    uniform_expected = interval([l["curves"]["fresh"]["1024"]["balanced_accuracy"] for l in inter],
                                [1 / 3] * len(inter))
    passed = (comparisons["linear"]["log_loss"]["ci95"][1] < 0
              and comparisons["linear"]["accuracy"]["ci95"][0] > 0
              and comparisons["majority"]["log_loss"]["ci95"][1] < 0
              and uniform_expected["ci95"][0] > 0)
    return dict(methods=summary, interaction_minus= comparisons,
                balanced_minus_chance=uniform_expected, hypothesis_pass=passed)


def worker(name, seeds):
    cpu, wall = time.process_time(), time.perf_counter()
    lives = [dict(seed=s, **evaluate(name, s)) for s in seeds]
    return dict(lives=lives, resources=dict(cpu_seconds=time.process_time() - cpu,
                wall_seconds=time.perf_counter() - wall, peak_rss_bytes=peak_working_set(),
                joules=None))


class Checks(unittest.TestCase):
    def test_learning_and_freeze(self):
        obs = worlds.Observation(1, 2, 0, 1)
        for name in METHODS:
            m = factory(name)
            for y in (0, 1, 2, 1):
                p = m.predict(obs)
                self.assertAlmostEqual(sum(p), 1)
                finish(m, obs, y, True)
            def slow():
                if isinstance(m, LocalMixture):
                    return copy.deepcopy((m.components, m.buffer, m.streak, m.updates))
                if isinstance(m, worlds.CueStats):
                    return copy.deepcopy((m.counts, m.weights))
                return copy.deepcopy(m.__dict__)
            before = slow()
            run(m, [worlds.Trial(obs, 1, 0, 0)] * 4, learn=False, labels=False)
            self.assertEqual(before, slow())

    def test_stream_separation(self):
        a = stream(DEV[0])
        self.assertEqual(a, stream(DEV[0]))
        w = worlds.World("C", DEV[0])
        self.assertTrue(all((t.obs.a, t.obs.b) not in w.held for t in a[1]))
        self.assertTrue(all((t.obs.a, t.obs.b) in w.held for ts in a[2].values() for t in ts))
        self.assertEqual(tuple(worlds.Observation.__slots__), ("a", "b", "z1", "z2"))
        self.assertTrue(set(DEV).isdisjoint(TEST))

    def test_interaction_gradient(self):
        m = Interaction()
        obs = worlds.Observation(1, 2, 0, 1)
        before = copy.deepcopy((m.factors, m.output))
        m.predict(obs)
        m.feedback(2)
        self.assertNotEqual(before, (m.factors, m.output))
        self.assertEqual(m.updates, 1)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("self-test", "dev", "test"):
        mode.add_argument("--" + flag, action="store_true")
    mode.add_argument("--worker", choices=METHODS)
    parser.add_argument("--split", choices=("dev", "test"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.self_test:
        raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(Checks)).wasSuccessful())
    if args.worker:
        if not args.split:
            parser.error("--worker requires --split")
        print(json.dumps(worker(args.worker, DEV if args.split == "dev" else TEST), allow_nan=False))
        return
    split = "dev" if args.dev else "test"
    results = {}
    for name in METHODS:
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", name,
                            "--split", split], capture_output=True, text=True, check=True)
        results[name] = json.loads(p.stdout)
    output = dict(split=split, seeds=DEV if args.dev else TEST, results=results,
                  summary=summarize(results))
    if args.out:
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(split=split, hypothesis_pass=output["summary"]["hypothesis_pass"])))


if __name__ == "__main__":
    main()
