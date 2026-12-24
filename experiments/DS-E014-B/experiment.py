"""DS-E014-B: fixed protocol evaluation; world internals stay in the evaluator."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from digital_seed.local_mixture import LocalMixture
from digital_seed.lifelong import encode, peak_working_set, secure_directory

spec = importlib.util.spec_from_file_location("e014a", ROOT / "experiments/DS-E014-A/experiment.py")
world_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = world_module
spec.loader.exec_module(world_module)
World = world_module.World


class Recency:
    def __init__(self):
        self.table = [[1 / 3] * 3 for _ in range(9)]

    def predict(self, obs):
        return self.table[3 * obs.a + obs.b][:]

    def feedback(self, y, learn=True):
        if learn:
            row = self.table[self.x]
            for i in range(3):
                row[i] *= 0.7
            row[y] += 0.3

    def begin(self, obs):
        self.x = 3 * obs.a + obs.b
        return self.predict(obs)


def run(model, trials, learn=True):
    hits = []
    for t in trials:
        p = model.begin(t.obs) if isinstance(model, Recency) else model.predict(t.obs)
        action = max(range(3), key=p.__getitem__)
        hits.append(int(action == t.outcome))
        model.feedback(t.outcome, learn=learn)
    return hits


def mean(xs):
    return statistics.fmean(xs)


def interval(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(912)
    samples = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return {"delta": mean(diffs), "ci95": [samples[50], samples[1950]]}


def frozen(model, prefix, probes):
    clone = copy.deepcopy(model)
    run(clone, prefix, False)
    return mean(run(clone, probes, False))


def streams(family, seed):
    rng = random.Random(seed ^ 0xABAB)
    a, b = rng.sample(range(3), 2)
    world = World(family, seed)
    segments = [[world.step(c) for _ in range(256)] for c in (a, b, a)]
    probe = copy.deepcopy(world)
    probe.rng = random.Random(seed ^ 0xF00D)
    prefix = [probe.step(a) for _ in range(32)]
    probes = [probe.step(a) for _ in range(64)]
    continuous = World(family, seed)
    stream = [continuous.step() for _ in range(1024)]
    return segments, prefix, probes, stream


def evaluate(family, seed):
    segments, prefix, probes, stream = streams(family, seed)
    result = {}
    for name, factory in (("local", LocalMixture), ("recency", Recency)):
        model = factory()
        hits = run(model, stream)
        acquisition = {str(n): mean(hits[:n]) for n in (256, 512, 1024)}
        model = factory()
        first = run(model, segments[0])
        frozen_a = frozen(model, prefix, probes)
        middle = run(model, segments[1])
        frozen_b = frozen(model, prefix, probes)
        returned = run(model, segments[2])
        naive = run(factory(), segments[2])
        state = model.state() if name == "local" else model.table
        result[name] = dict(acquisition=acquisition, first=mean(first), middle=mean(middle),
                            frozen_a=frozen_a, frozen_after_b=frozen_b,
                            return32=mean(returned[:32]), return256=mean(returned),
                            naive32=mean(naive[:32]), state_bytes=len(encode(state)),
                            updates=model.updates if name == "local" else 768,
                            components=len(model.components) if name == "local" else None)
    return result


def experiment(seeds):
    results = {}
    for family in "AB":
        lives = [{"seed": seed, "methods": evaluate(family, seed)} for seed in seeds]
        summary = {}
        for name in ("local", "recency"):
            ms = [r["methods"][name] for r in lives]
            summary[name] = {k: mean([m[k] for m in ms]) for k in
                             ("first", "middle", "frozen_a", "frozen_after_b",
                              "return32", "return256", "naive32", "state_bytes", "updates")}
            summary[name]["acquisition"] = {n: mean([m["acquisition"][n] for m in ms])
                                             for n in ("256", "512", "1024")}
            summary[name]["retention"] = interval([m["frozen_after_b"] for m in ms],
                                                  [m["frozen_a"] for m in ms])
            summary[name]["return_gain"] = interval([m["return32"] for m in ms],
                                                    [m["naive32"] for m in ms])
            if name == "local":
                summary[name]["components"] = mean([m["components"] for m in ms])
        contrast = interval([r["methods"]["local"]["acquisition"]["1024"] for r in lives],
                            [r["methods"]["recency"]["acquisition"]["1024"] for r in lives])
        local = summary["local"]
        passed = (contrast["ci95"][0] > 0 and local["return_gain"]["ci95"][0] > 0
                  and local["retention"]["delta"] >= -0.05)
        results[family] = dict(lives=lives, summary=summary, acquisition_vs_recency=contrast,
                               criterion_pass=passed)
    return results


class Checks(unittest.TestCase):
    def test_growth_and_local_updates(self):
        m = LocalMixture()
        obs = world_module.Observation(0, 0, 0, 0)
        for y in [0] * 12 + [1] * 4:
            p = m.predict(obs)
            self.assertAlmostEqual(sum(p), 1.0)
            m.feedback(y)
        self.assertGreater(len(m.components), 1)
        restored = LocalMixture.restore(m.state())
        for y in (2, 0, 1, 2):
            self.assertEqual(m.predict(obs), restored.predict(obs))
            m.feedback(y)
            restored.feedback(y)
        self.assertEqual(m.state(), restored.state())

    def test_causal_interface_and_freeze(self):
        _, prefix, probes, _ = streams("B", 32000)
        model = LocalMixture()
        run(model, prefix)
        before = model.state()
        run(model, probes, False)
        after = model.state()
        for key in ("components", "buffer", "streak", "updates"):
            self.assertEqual(before[key], after[key])

    def test_checkpoint_exact_continuation(self):
        import subprocess
        import tempfile
        from types import SimpleNamespace
        _, prefix, probes, _ = streams("A", 32001)
        model = LocalMixture()
        run(model, prefix)
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory) / "control"
            secure_directory(private, create=True)
            path = private / "synthetic.json"
            model.save(path)
            script = """
import json, sys
from pathlib import Path
from types import SimpleNamespace
from digital_seed.local_mixture import LocalMixture
from digital_seed.lifelong import digest
m = LocalMixture.load(Path(sys.argv[1]))
out = []
for t in json.loads(sys.stdin.read()):
    p = m.predict(SimpleNamespace(**t['obs']))
    out.append(p)
    m.feedback(t['y'])
print(json.dumps([out, digest(m.state())]))
"""
            from digital_seed.lifelong import digest
            payload = [{"obs": {k: getattr(t.obs, k) for k in ("a", "b", "z1", "z2")},
                        "y": t.outcome} for t in probes]
            proc = subprocess.run([sys.executable, "-c", script, str(path)], input=json.dumps(payload),
                                  capture_output=True, text=True, check=True, cwd=ROOT)
            expected = []
            for t in probes:
                expected.append(model.predict(t.obs))
                model.feedback(t.outcome)
            self.assertEqual(json.loads(proc.stdout), [expected, digest(model.state())])

    def test_pending_and_checksum(self):
        import tempfile
        m = LocalMixture()
        obs = world_module.Observation(0, 1, 2, 0)
        m.predict(obs)
        with self.assertRaises(ValueError):
            m.state()
        with self.assertRaises(ValueError):
            m.predict(obs)
        m.feedback(1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "synthetic.json"
            m.save(path)
            envelope = json.loads(path.read_text(encoding="utf-8"))
            envelope["state"]["updates"] += 1
            path.write_text(json.dumps(envelope), encoding="utf-8")
            with self.assertRaises(ValueError):
                LocalMixture.load(path)


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    for flag in ("--self-test", "--dev", "--test"):
        g.add_argument(flag, action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.self_test:
        raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(Checks)).wasSuccessful())
    seeds = list(range(32000, 32004) if args.dev else range(42000, 42016))
    cpu, wall = time.process_time(), time.perf_counter()
    results = experiment(seeds)
    resources = dict(cpu_seconds=time.process_time() - cpu, wall_seconds=time.perf_counter() - wall,
                     process_peak_resident_bytes=peak_working_set(), joules=None)
    output = dict(split="dev" if args.dev else "test", seeds=seeds, results=results, resources=resources)
    if args.out:
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": {f: r["criterion_pass"] for f, r in results.items()},
                      "resources": resources}))


if __name__ == "__main__":
    main()
