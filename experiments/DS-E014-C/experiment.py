"""DS-E014-C. Causal synthetic evaluation, standard library only."""
import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
import pickle
import random
import statistics
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from digital_seed.local_mixture import LocalMixture, expert, normalize, update
from digital_seed.lifelong import peak_working_set

spec = importlib.util.spec_from_file_location("e014a", ROOT / "experiments/DS-E014-A/experiment.py")
worlds = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = worlds
spec.loader.exec_module(worlds)
World = worlds.World
METHODS = ("growth", "fixed1", "fixed3", "context", "cue", "factor")
POINTS = (0, 8, 32, 128, 512, 1024)
DEV = (51000, 51001)
TEST = tuple(range(52000, 52012))


class FixedMixture(LocalMixture):
    """Same local predictor, with creation disabled and optional initial allocation."""
    def __init__(self, n):
        super().__init__()
        self.components = [expert() for _ in range(n)]
        self.belief = [1 / n] * n

    def feedback(self, y, learn=True):
        if self.pending is None or type(y) is not int or not 0 <= y < 3:
            raise ValueError("Expected pending prediction and outcome")
        x, z1, z2, weights, rows = self.pending
        posterior = normalize([w * row[y] for w, row in zip(weights, rows)])
        if learn:
            # Distribute the first 12 events to break symmetry without labels.
            winner = (self.updates % len(self.components)
                      if len(self.components) > 1 and self.updates < 12
                      else max(range(len(posterior)), key=posterior.__getitem__))
            update(self.components[winner], [self.prev, x, z1, z2, y])
            self.updates += 1
        self.belief, self.prev, self.pending = posterior, x, None


def factory(name):
    return {"growth": LocalMixture, "fixed1": lambda: FixedMixture(1),
            "fixed3": lambda: FixedMixture(3), "context": worlds.ContextStats,
            "cue": worlds.CueStats, "factor": lambda: worlds.CueStats(factor=True)}[name]()


def finish(model, obs, y, learn):
    """Only observed outcomes enter feedback. Unlabelled probes advance fast state."""
    if isinstance(model, LocalMixture):
        if y is None:
            x, _, _, weights, _ = model.pending
            model.belief, model.prev, model.pending = weights, x, None
        else:
            model.feedback(y, learn=learn)
    else:
        model.feedback(obs, y, None, learn=learn)


def run(model, trials, learn=True, labels=True):
    hits, losses = [], []
    for t in trials:
        p = model.predict(t.obs)
        action = max(range(3), key=p.__getitem__)
        hits.append(int(action == t.outcome))
        losses.append(-math.log(max(p[t.outcome], 1e-15)))
        finish(model, t.obs, t.outcome if labels else None, learn)
    return hits, losses


def metrics(scores, n=None):
    h, l = scores
    if n is not None:
        h, l = h[:n], l[:n]
    return dict(accuracy=statistics.fmean(h), log_loss=statistics.fmean(l))


def area(curve, end):
    points = [p for p in POINTS if p <= end]
    return sum((b - a) * (curve[str(a)]["accuracy"] + curve[str(b)]["accuracy"]) / 2
               for a, b in zip(points, points[1:])) / end


def stream(seed):
    a, b, c = World("A", 2 * seed), World("B", 2 * seed + 1), World("C", seed)
    prior = [a.step() for _ in range(512)] + [b.step() for _ in range(512)]
    training = [c.step() for _ in range(2048)]
    # Recreate the C trajectory to fork at each checkpoint, without touching training RNG.
    fork = World("C", seed)
    probes = {}
    for step in range(2049):
        if step in POINTS or step == 2048:
            clone = copy.deepcopy(fork)
            clone.rng = random.Random(seed ^ (step << 20) ^ 0xC0DE)
            probes[step] = [clone.step(held=True) for _ in range(192)]
        if step < 2048:
            fork.step()
    returns = {}
    for family, world in (("A", a), ("B", b)):
        clone = copy.deepcopy(world)
        clone.rng = random.Random(seed ^ (ord(family) << 16))
        context = seed % 3
        returns[family] = [clone.step(context) for _ in range(96)]
    return prior, training, probes, returns


def snapshot(model):
    state = model.state() if isinstance(model, LocalMixture) else model.__dict__
    return dict(bytes=len(pickle.dumps(state, protocol=5)),
                components=len(model.components) if isinstance(model, LocalMixture) else None,
                updates=model.updates if isinstance(model, LocalMixture) else None)


def return_metrics(model, fresh, trials):
    clone = copy.deepcopy(model)
    run(clone, trials[:32], learn=False)
    frozen = metrics(run(clone, trials[32:], learn=False, labels=False))
    online = metrics(run(copy.deepcopy(model), trials[:32]))
    naive = metrics(run(copy.deepcopy(fresh), trials[:32]))
    return dict(frozen=frozen, return32=online, fresh32=naive)


def evaluate(name, seed):
    prior, training, probes, returns = stream(seed)
    warm, fresh = factory(name), factory(name)
    run(warm, prior)
    before = {f: return_metrics(warm, factory(name), ts) for f, ts in returns.items()}
    curves = {"warm": {}, "fresh": {}}
    scores = {"warm": ([], []), "fresh": ([], [])}
    states = {}
    for label, model, limit in (("warm", warm, 1024), ("fresh", fresh, 2048)):
        previous = 0
        for point in (*POINTS, 2048):
            if point > limit:
                break
            h, l = run(model, training[previous:point])
            scores[label][0].extend(h)
            scores[label][1].extend(l)
            clone = copy.deepcopy(model)
            curves[label][str(point)] = metrics(run(clone, probes[point], learn=False, labels=False))
            if point == 1024:
                states[label] = snapshot(model)
            previous = point
    after = {f: return_metrics(warm, factory(name), ts) for f, ts in returns.items()}
    for label in curves:
        curves[label]["auc0_32"] = area(curves[label], 32)
        curves[label]["auc0_1024"] = area(curves[label], 1024)
    return dict(curves=curves, train32={k: metrics(v, 32) for k, v in scores.items()},
                train1024={k: metrics(v, 1024) for k, v in scores.items()},
                return_before=before, return_after=after, state1024=states)


def interval(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(912)
    draws = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return dict(delta=statistics.fmean(diffs), ci95=[draws[50], draws[1950]])


def worker(name, seeds):
    cpu, wall = time.process_time(), time.perf_counter()
    lives = [dict(seed=s, **evaluate(name, s)) for s in seeds]
    return dict(lives=lives, resources=dict(cpu_seconds=time.process_time() - cpu,
                wall_seconds=time.perf_counter() - wall, peak_rss_bytes=peak_working_set(),
                joules=None))


def summarize(results):
    summary = {}
    for name, result in results.items():
        lives = result["lives"]
        def values(fn):
            return [fn(life) for life in lives]
        def avg(fn):
            return statistics.fmean(values(fn))
        def contrast(fn, gn):
            return interval(values(fn), values(gn))
        transfer = contrast(lambda r: r["curves"]["warm"]["auc0_32"],
                            lambda r: r["curves"]["fresh"]["auc0_32"])
        full = contrast(lambda r: r["curves"]["warm"]["auc0_1024"],
                        lambda r: r["curves"]["fresh"]["auc0_1024"])
        curves = {}
        for branch in ("warm", "fresh"):
            points = (*POINTS, 2048) if branch == "fresh" else POINTS
            curves[branch] = {str(p): {k: avg(lambda r: r["curves"][branch][str(p)][k])
                                      for k in ("accuracy", "log_loss")} for p in points}
            for k in ("auc0_32", "auc0_1024"):
                curves[branch][k] = avg(lambda r: r["curves"][branch][k])
        returns = {}
        for f in "AB":
            returns[f] = dict(
                frozen_change=contrast(lambda r: r["return_after"][f]["frozen"]["accuracy"],
                                       lambda r: r["return_before"][f]["frozen"]["accuracy"]),
                return_gain=contrast(lambda r: r["return_after"][f]["return32"]["accuracy"],
                                     lambda r: r["return_after"][f]["fresh32"]["accuracy"]),
                frozen_before=avg(lambda r: r["return_before"][f]["frozen"]["accuracy"]),
                frozen_after=avg(lambda r: r["return_after"][f]["frozen"]["accuracy"]))
        summary[name] = dict(curves=curves, early_transfer=transfer, full_transfer=full,
            transfer_pass=transfer["ci95"][0] > 0 and full["ci95"][0] >= -0.02,
            equal_total=contrast(lambda r: r["curves"]["warm"]["1024"]["accuracy"],
                                 lambda r: r["curves"]["fresh"]["2048"]["accuracy"]),
            train={branch: {n: {k: avg(lambda r: r["train" + n][branch][k])
                                     for k in ("accuracy", "log_loss")}
                               for n in ("32", "1024")} for branch in ("warm", "fresh")},
            returns=returns, state1024={branch: {
                k: (avg(lambda r: r["state1024"][branch][k])
                    if lives[0]["state1024"][branch][k] is not None else None)
                for k in ("bytes", "components", "updates")} for branch in ("warm", "fresh")})
    growth = {}
    for branch in ("warm", "fresh"):
        growth[branch] = {}
        for fixed in ("fixed1", "fixed3"):
            g, f = results["growth"]["lives"], results[fixed]["lives"]
            growth[branch][fixed] = interval([r["curves"][branch]["auc0_1024"] for r in g],
                                             [r["curves"][branch]["auc0_1024"] for r in f])
    return dict(methods=summary, growth_contrasts=growth,
                growth_pass=all(v["ci95"][0] > 0 for v in growth["warm"].values()))


class Checks(unittest.TestCase):
    def test_interface_and_growth(self):
        obs = worlds.Observation(0, 0, 0, 0)
        models = [factory(m) for m in METHODS]
        for model in models:
            for y in [0] * 12 + [1] * 4:
                p = model.predict(obs)
                self.assertAlmostEqual(sum(p), 1)
                finish(model, obs, y, True)
        self.assertGreater(len(models[0].components), 1)
        self.assertEqual(len(models[1].components), 1)
        self.assertEqual(len(models[2].components), 3)

    def test_split_and_stream(self):
        a, b = stream(51000), stream(51000)
        self.assertEqual(a, b)
        w = World("C", 51000)
        self.assertTrue(all((t.obs.a, t.obs.b) not in w.held for t in a[1]))
        self.assertTrue(all((t.obs.a, t.obs.b) in w.held for ts in a[2].values() for t in ts))
        self.assertEqual(tuple(worlds.Observation.__slots__), ("a", "b", "z1", "z2"))

    def test_frozen_and_hidden_labels(self):
        obs = worlds.Observation(0, 1, 2, 0)
        for name in METHODS:
            model = factory(name)
            for y in (0, 1, 2, 0):
                model.predict(obs)
                finish(model, obs, y, True)
            before = snapshot(model)
            if isinstance(model, LocalMixture):
                slow = copy.deepcopy((model.components, model.buffer, model.streak, model.updates))
            else:
                slow = copy.deepcopy({k: v for k, v in model.__dict__.items()
                                      if k not in ("belief", "prev", "pending")})
            for _ in range(4):
                model.predict(obs)
                finish(model, obs, None, False)
            if isinstance(model, LocalMixture):
                self.assertEqual(slow, (model.components, model.buffer, model.streak, model.updates))
            else:
                self.assertEqual(slow, {k: v for k, v in model.__dict__.items()
                                        if k not in ("belief", "prev", "pending")})
            self.assertGreater(before["bytes"], 0)

    def test_fixed1_matches_growth_before_creation(self):
        a, b = LocalMixture(), FixedMixture(1)
        obs = worlds.Observation(1, 2, 0, 1)
        for y in (0, 1, 2):
            self.assertEqual(a.predict(obs), b.predict(obs))
            a.feedback(y)
            b.feedback(y)
        self.assertEqual(len(a.components), 1)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("self-test", "dev", "test"):
        group.add_argument("--" + flag, action="store_true")
    group.add_argument("--worker", choices=METHODS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--split", choices=("dev", "test"))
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
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", name,
                               "--split", split], capture_output=True, text=True, check=True)
        results[name] = json.loads(proc.stdout)
    output = dict(split=split, seeds=DEV if args.dev else TEST, results=results,
                  summary=summarize(results))
    if args.out:
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(split=split, growth_pass=output["summary"]["growth_pass"],
                          transfer={m: v["transfer_pass"] for m, v in output["summary"]["methods"].items()})))


if __name__ == "__main__":
    main()
