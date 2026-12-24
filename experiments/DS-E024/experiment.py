"""DS-E024 isolated predictive structure pilot. No core or persistent learner state."""
import argparse
import ctypes
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(240100, 240112))
DEV = 240001
CHECKS = (16, 32, 64, 128, 256)
PAIRS = tuple(itertools.combinations(range(6), 2))
FUNCTIONS = tuple(f for f in range(16) if
                  any(((f >> i) ^ (f >> (i ^ 2))) & 1 for i in range(4)) and
                  any(((f >> i) ^ (f >> (i ^ 1))) & 1 for i in range(4)))
KEYS = tuple(range(64))


def row(key, pair):
    a, b = pair
    return (((key >> a) & 1) << 1) | ((key >> b) & 1)


def value(key, pair, function):
    return (function >> row(key, pair)) & 1


def candidates():
    return [(p, f) for p in PAIRS for f in FUNCTIONS]


def identifiable(states):
    keys = [k for k in KEYS if (k & 15) in states]
    signatures = {tuple(value(k, p, f) for k in keys) for p, f in candidates()}
    return len(signatures) == len(PAIRS) * len(FUNCTIONS)


def design(seed):
    rng = random.Random(seed)
    for _ in range(10000):
        held = tuple(sorted(rng.sample(range(16), 4)))
        train = tuple(s for s in range(16) if s not in held)
        if identifiable(train):
            return held, train
    raise RuntimeError("No identifiable split; stop before generating outcomes")


def world(seed, unstructured=False):
    held, train = design(seed)
    rng = random.Random(seed + 1000000)
    parents = tuple(rng.choice(PAIRS) for _ in range(3))
    funcs = tuple(rng.choice(FUNCTIONS) for _ in range(3))
    if unstructured:
        raw = tuple(tuple(rng.randrange(2) for _ in range(3)) for k in KEYS)
    else:
        raw = tuple(tuple(value(k, parents[j], funcs[j]) for j in range(3)) for k in KEYS)
    stream_rng = random.Random(seed + 2000000)
    keys = [stream_rng.choice(train) | (stream_rng.randrange(4) << 4) for _ in range(256)]
    stream = [(k, raw[k]) for k in keys]
    fixed_rng = random.Random(seed + 3000000)
    fixed = tuple(fixed_rng.choice(PAIRS) for _ in range(3))
    return held, parents, funcs, raw, stream, fixed


class Tables:
    """Independent Beta(1,1) rows. Log evidence updated before each count."""
    def __init__(self, pairs):
        self.pairs = pairs
        self.counts = [[[0, 0] for _ in range(4)] for p in pairs]
        self.logs = [0.0] * len(pairs)
        self.updates = 0

    def update(self, key, bit):
        for i, p in enumerate(self.pairs):
            c = self.counts[i][row(key, p)]
            self.logs[i] += math.log((c[bit] + 1) / (sum(c) + 2))
            c[bit] += 1
            self.updates += 1

    def weights(self):
        m = max(self.logs)
        w = [math.exp(x - m) for x in self.logs]
        z = sum(w)
        return [x / z for x in w]

    def probabilities(self, key):
        return [(c[1] + 1) / (sum(c) + 2)
                for p, counts in zip(self.pairs, self.counts)
                for c in [counts[row(key, p)]]]

    def predict(self, key, mode="mix"):
        ps = self.probabilities(key)
        if mode == "select":
            return ps[max(range(len(self.logs)), key=self.logs.__getitem__)]
        return sum(p * w for p, w in zip(ps, self.weights()))

    def batch(self):
        logs = [sum(math.lgamma(c[0] + 1) + math.lgamma(c[1] + 1)
                    - math.lgamma(sum(c) + 2) for c in counts)
                for counts in self.counts]
        m = max(logs)
        ws = [math.exp(x - m) for x in logs]
        z = sum(ws)
        return [w / z for w in ws]


class Flat:
    def __init__(self):
        self.counts = [[0, 0] for _ in KEYS]
        self.updates = 0

    def update(self, key, bit):
        self.counts[key][bit] += 1
        self.updates += 1

    def predict(self, key):
        c = self.counts[key]
        return (c[1] + 1) / (sum(c) + 2)


def batch_model(stream, output):
    """Rebuild sufficient statistics directly from the available prefix."""
    m = Tables(PAIRS)
    for key, bits in stream:
        for i, pair in enumerate(PAIRS):
            m.counts[i][row(key, pair)][bits[output]] += 1
            m.updates += 1
    return m


def packed(model):
    return json.dumps(model.__dict__, separators=(",", ":"), allow_nan=False).encode()


def evaluate(predict, held, truth):
    keys = [k for k in KEYS if (k & 15) in held]
    predictions = {k: [predict(j, k) for j in range(3)] for k in keys}
    loss = brier = 0.0
    bins = [[0, 0.0, 0] for _ in range(10)]
    for k in keys:
        for j, p in enumerate(predictions[k]):
            y = truth[k][j]
            loss -= math.log2(p if y else 1 - p)
            brier += (p - y) ** 2
            b = bins[min(9, int(p * 10))]
            b[0] += 1
            b[1] += p
            b[2] += y
    n = len(keys) * 3
    # Goal is output 0 = 1. Average uniformly over tied maximizing actions.
    regret = 0.0
    for state in held:
        actions = [state | (a << 4) for a in range(4)]
        best = max(predictions[k][0] for k in actions)
        chosen = [k for k in actions if abs(predictions[k][0] - best) <= 1e-12]
        regret += max(truth[k][0] for k in actions) - statistics.mean(truth[k][0] for k in chosen)
    return {"loss": loss / n, "brier": brier / n,
            "ece": sum(abs(p - y) for count, p, y in bins if count) / n,
            "calibration_bins": bins, "goal_regret": regret / len(held)}


def run_world(seed, unstructured=False):
    held, parents, funcs, truth, stream, fixed = world(seed, unstructured)
    models = {
        "mixture": [Tables(PAIRS) for _ in range(3)],
        "flat": [Flat() for _ in range(3)],
        "random_pair": [Tables((p,)) for p in fixed],
    }
    if not unstructured:
        models["oracle"] = [Tables((p,)) for p in parents]
    cpu = {name: 0.0 for name in models}
    snapshots = {}
    for t, (key, bits) in enumerate(stream, 1):
        for name, ms in models.items():
            start = time.process_time()
            for j, model in enumerate(ms):
                model.update(key, bits[j])
            cpu[name] += time.process_time() - start
        if t not in CHECKS:
            continue
        before = {name: [packed(m) for m in ms] for name, ms in models.items()}
        mix = models["mixture"]
        batch_start = time.process_time()
        batch_models = [batch_model(stream[:t], j) for j in range(3)]
        batch_weights = [m.batch() for m in batch_models]
        batch_cpu = time.process_time() - batch_start
        if any(a.counts != b.counts for a, b in zip(mix, batch_models)):
            raise AssertionError("Online/batch counts mismatch")
        max_error = max(abs(a-b) for m, ws in zip(mix, batch_weights)
                        for a, b in zip(m.weights(), ws))
        if max_error > 1e-9:
            raise AssertionError("Online/batch evidence mismatch")
        # Shuffle only the available prefix, preserving joint outcome vectors.
        shuffled = [bits for _, bits in stream[:t]]
        random.Random(seed + 4000000 + t).shuffle(shuffled)
        sh = [Tables(PAIRS) for _ in range(3)]
        start = time.process_time()
        for (key, _), bits in zip(stream[:t], shuffled):
            for j, m in enumerate(sh):
                m.update(key, bits[j])
        shuffle_cpu = time.process_time() - start
        predictors = {}
        for name, ms in models.items():
            predictors[name] = lambda j, k, ms=ms: ms[j].predict(k)
        predictors["max_evidence"] = lambda j, k: mix[j].predict(k, "select")
        predictors["batch"] = lambda j, k: sum(p*w for p, w in zip(batch_models[j].probabilities(k), batch_weights[j]))
        predictors["shuffled"] = lambda j, k: sh[j].predict(k)
        predictors["chance"] = lambda j, k: 0.5
        scores = {name: evaluate(fn, held, truth) for name, fn in predictors.items()}
        after = {name: [packed(m) for m in ms] for name, ms in models.items()}
        if before != after:
            raise AssertionError("Evaluation modified learner")
        chosen = [PAIRS[max(range(len(m.logs)), key=m.logs.__getitem__)] for m in mix]
        snapshots[str(t)] = {
            "scores": scores,
            "true_pair_mass": [m.weights()[PAIRS.index(p)] for m, p in zip(mix, parents)] if not unstructured else None,
            "selected_pairs": chosen,
            "selected_correct": [a == b for a, b in zip(chosen, parents)] if not unstructured else None,
            "batch_weight_max_error": max_error,
            "state_bytes": {name: sum(len(b) for b in bs) for name, bs in before.items()},
            "updates": {**{name: sum(m.updates for m in ms) for name, ms in models.items()},
                        "shuffled_prefix": sum(m.updates for m in sh),
                        "batch_prefix": sum(m.updates for m in batch_models)},
            "training_cpu_seconds": {**cpu, "shuffled_prefix": shuffle_cpu, "batch_prefix": batch_cpu},
        }
    return {"seed": seed, "held_states": held, "parents": parents if not unstructured else None,
            "functions": funcs if not unstructured else None, "snapshots": snapshots}


def bootstrap(values):
    rng = random.Random(240099)
    n = len(values)
    samples = sorted(statistics.mean(rng.choices(values, k=n)) for _ in range(2000))
    return [samples[49], samples[1949]]


def summarize(worlds):
    out = {}
    for t in CHECKS:
        snaps = [w["snapshots"][str(t)] for w in worlds]
        names = snaps[0]["scores"]
        means = {name: {metric: statistics.mean(s["scores"][name][metric] for s in snaps)
                        for metric in ("loss", "brier", "ece", "goal_regret")} for name in names}
        diffs = {}
        for name in ("flat", "random_pair", "shuffled", "max_evidence", "batch", "oracle"):
            if name in names:
                ds = [s["scores"][name]["loss"] - s["scores"]["mixture"]["loss"] for s in snaps]
                diffs[name] = {"mean": statistics.mean(ds), "ci95": bootstrap(ds)}
        masses = [x for s in snaps for x in (s["true_pair_mass"] or [])]
        correct = [x for s in snaps for x in (s["selected_correct"] or [])]
        out[str(t)] = {"means": means, "control_minus_mixture_loss": diffs,
                       "mean_true_pair_mass": statistics.mean(masses) if masses else None,
                       "pair_selection_accuracy": statistics.mean(correct) if correct else None}
    return out


def decision(summary):
    at64 = summary["64"]["control_minus_mixture_loss"]
    at256 = summary["256"]["control_minus_mixture_loss"]
    gain = all(at64[n]["mean"] >= 0.1 and at64[n]["ci95"][0] > 0 for n in ("flat", "random_pair"))
    gap = -at256["oracle"]["mean"]
    # A shuffled model meeting both registered control gains invalidates support.
    sh = summary["64"]["means"]["shuffled"]["loss"]
    shuffle_ok = not all(summary["64"]["means"][n]["loss"] - sh >= 0.1 for n in ("flat", "random_pair"))
    return {"gain_at_64": gain, "oracle_gap_at_256": gap, "gap_ok": gap <= 0.1,
            "shuffle_ok": shuffle_ok, "numeric_pass": gain and gap <= 0.1 and shuffle_ok}


def peak_rss():
    if os.name == "nt":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize",
                "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return c.PeakWorkingSetSize
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if not args.run:
        ap.error("Use --run after the Git preregistration")
    dest = HERE / "results.json"
    if dest.exists():
        raise SystemExit("Results already exist; refusing to overwrite")
    start, cpu = time.perf_counter(), time.process_time()
    # Preflight every split without generating any outcomes.
    splits = {str(s): design(s)[0] for s in SEEDS}
    results = {"splits": splits, "structured": [], "unstructured": [], "energy": "NOT_MEASURED"}
    try:
        for kind in ("structured", "unstructured"):
            for seed in SEEDS:
                if time.process_time() - cpu > 60 or peak_rss() > 512 * 1024**2:
                    raise RuntimeError("Resource budget exceeded")
                results[kind].append(run_world(seed, kind == "unstructured"))
        results["summary"] = {kind: summarize(results[kind]) for kind in ("structured", "unstructured")}
        results["decision"] = decision(results["summary"]["structured"])
        results["status"] = "COMPLETE"
    except Exception as exc:
        results["status"] = "STOPPED"
        results["error"] = repr(exc)
        raise
    finally:
        results["resources"] = {"cpu_seconds": time.process_time() - cpu,
                                "wall_seconds": time.perf_counter() - start,
                                "peak_rss_bytes": peak_rss(), "processes": 1}
        if results["resources"]["cpu_seconds"] > 60 or results["resources"]["peak_rss_bytes"] > 512 * 1024**2:
            results["status"] = "BUDGET_EXCEEDED"
        dest.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": results["status"], "decision": results.get("decision"),
                      "resources": results["resources"]}, indent=2))


if __name__ == "__main__":
    main()
