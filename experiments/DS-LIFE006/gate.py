"""Evaluator-only DS-LIFE006 gate. Run once after the preregistration commit."""
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import time

HERE = Path(__file__).resolve().parent
SEEDS = (910001, 910002, 910003, 910004)
ORIENTATION = 6
SCORED = 128
N = 5
CPU_LIMIT = 60
RSS_LIMIT = 128 * 1024 * 1024
LOCK_FILES = (".gitattributes", "PROTOCOL.md", "gate.py", "test_gate.py")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rng_for(seed, label):
    value = digest(f"{seed}:{label}".encode("utf-8"))
    return random.Random(int(value, 16))


def system(seed):
    rng = rng_for(seed, "structure-v1")
    transitions = []
    for _ in range(2):
        rows = []
        for _ in range(N):
            row = [rng.gammavariate(0.3, 1.0) for _ in range(N)]
            total = sum(row)
            rows.append([v / total for v in row])
        transitions.append(rows)
    emissions = [rng.betavariate(0.4, 0.4) for _ in range(N)]
    return transitions, emissions


def categorical(row, u):
    cumulative = 0.0
    for j, value in enumerate(row):
        cumulative += value
        if u < cumulative:
            return j
    return len(row) - 1


def probe(seed, transitions, emissions, length):
    inputs = rng_for(seed, "C-input-v1")
    states = rng_for(seed, "C-state-v1")
    outcomes = rng_for(seed, "C-emission-v1")
    state = states.randrange(N)
    pairs = []
    for _ in range(length):
        x = int(inputs.random() < 0.5)
        state = categorical(transitions[x][state], states.random())
        y = int(outcomes.random() < emissions[state])
        pairs.append((x, y))
    return pairs


def advance(belief, matrix):
    return [sum(belief[i] * matrix[i][j] for i in range(N))
            for j in range(N)]


def predict(belief, x, transitions, emissions):
    q = advance(belief, transitions[x])
    return sum(q[j] * emissions[j] for j in range(N)), q


def reveal(q, y, emissions):
    weights = [q[j] * (emissions[j] if y else 1 - emissions[j])
               for j in range(N)]
    total = sum(weights)
    if total <= 0:
        raise ValueError("Impossible observation under filter")
    return [v / total for v in weights]


def filter_pairs(prior, pairs, transitions, emissions):
    belief = prior[:]
    for x, y in pairs:
        _, q = predict(belief, x, transitions, emissions)
        belief = reveal(q, y, emissions)
    return belief


def cross_entropy(p, r):
    if not 0 <= p <= 1 or not 0 <= r <= 1:
        raise ValueError("Invalid probability")
    if (p > 0 and r == 0) or (p < 1 and r == 1):
        return math.inf
    return -(p * math.log2(r) if p else 0.0) - (
        (1 - p) * math.log2(1 - r) if p < 1 else 0.0)


def uniform():
    return [1 / N] * N


def marginals(transitions, length):
    mean = [[(transitions[0][i][j] + transitions[1][i][j]) / 2
             for j in range(N)] for i in range(N)]
    values = [uniform()]
    for _ in range(length):
        values.append(advance(values[-1], mean))
    return values


def predictions(pairs, transitions, emissions):
    """Yield predictions before revealing each scored outcome."""
    priors = marginals(transitions, len(pairs))
    full = uniform()
    for t, (x, y) in enumerate(pairs):
        p_full, q = predict(full, x, transitions, emissions)
        if t >= ORIENTATION:
            window = pairs[t - ORIENTATION:t]
            six = filter_pairs(priors[t - ORIENTATION], window,
                               transitions, emissions)
            six_uniform = filter_pairs(uniform(), window, transitions, emissions)
            p_six, _ = predict(six, x, transitions, emissions)
            p_uniform, _ = predict(six_uniform, x, transitions, emissions)
            p_root, _ = predict(priors[t], x, transitions, emissions)
            yield t, p_full, p_root, p_six, p_uniform
        full = reveal(q, y, emissions)


def evaluate(seed):
    transitions, emissions = system(seed)
    pairs = probe(seed, transitions, emissions, ORIENTATION + SCORED)
    losses = {k: [] for k in ("full", "no_history", "six", "six_uniform")}
    for _, p, root, six, uniform_six in predictions(pairs, transitions, emissions):
        for key, r in zip(losses, (p, root, six, uniform_six)):
            losses[key].append(cross_entropy(p, r))
    means = {k: math.fsum(v) / SCORED for k, v in losses.items()}
    return {
        "seed": seed,
        "probe_sha256": digest(bytes(2 * x + y for x, y in pairs)),
        "scored_positions": SCORED,
        "loss_bits": means,
        "gain_six_bits": means["no_history"] - means["six"],
        "six_minus_full_bits": means["six"] - means["full"],
        "uniform_minus_six_bits": means["six_uniform"] - means["six"],
    }


def peak_rss():
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                                          ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def check_budget():
    if time.process_time() > CPU_LIMIT or peak_rss() > RSS_LIMIT:
        raise RuntimeError("Resource budget exceeded")


def verify_lock():
    lock = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    if lock["python"] != platform.python_version():
        raise RuntimeError("Python version differs from lock")
    for name in LOCK_FILES:
        if digest((HERE / name).read_bytes()) != lock["sha256"][name]:
            raise RuntimeError(f"Hash mismatch: {name}")
    return lock


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()


def main():
    start = time.perf_counter()
    cpu_start = time.process_time()
    verify_lock()
    git("ls-files", "--error-unmatch", *LOCK_FILES, "manifest.json")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked tree must be clean before the gate")
    commit = git("rev-parse", "HEAD")
    target = HERE / "results.json"
    if target.exists():
        raise RuntimeError("Results already exist; refusing a second run")
    check_budget()
    worlds = []
    for seed in SEEDS:
        worlds.append(evaluate(seed))
        check_budget()
    mean_gain = math.fsum(w["gain_six_bits"] for w in worlds) / len(worlds)
    positive = sum(w["gain_six_bits"] > 0 for w in worlds)
    result = {
        "experiment": "DS-LIFE006",
        "preregistration_commit": commit,
        "manifest_sha256": digest((HERE / "manifest.json").read_bytes()),
        "python": platform.python_version(),
        "worlds": worlds,
        "mean_loss_bits": {
            k: math.fsum(w["loss_bits"][k] for w in worlds) / len(worlds)
            for k in worlds[0]["loss_bits"]},
        "mean_gain_six_bits": mean_gain,
        "positive_worlds": positive,
        "gate": "PASS" if mean_gain >= 0.03 and positive >= 3 else "FAIL",
        "cost": {
            "cpu_seconds": time.process_time() - cpu_start,
            "wall_seconds": time.perf_counter() - start,
            "peak_rss_bytes": peak_rss(),
            "energy": "NOT_MEASURED",
        },
    }
    with target.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Gate {result['gate']}; results written to {target.name}")


if __name__ == "__main__":
    main()
