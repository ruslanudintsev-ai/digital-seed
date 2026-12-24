"""Registered bounded experiment. World metadata never enters the E016 learner."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
BOOT_WALL = time.perf_counter()

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from digital_seed.lifelong import peak_working_set


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


b = module("e016b", "experiments/DS-E016-B/run.py")
c = module("e016c", "experiments/DS-E016-C/run.py")
DEV = tuple(range(121700, 121704))
TEST = tuple(range(121800, 121812))
POINTS = (0, 1, 2, 4, 8, 16, 32)
GROUPS = (tuple(range(4)), tuple(range(4, 12)), tuple(range(12, 28)))
METHODS = ("temporal", "raw", "whiten", "exact", "frequency", "ridge", "oracle")
LIMIT = 300.0
RSS = 512 * 1024**2
BUDGET = LIMIT


def digest(data):
    return hashlib.sha256(data).hexdigest()


def packed(obj):
    return pickle.dumps(obj, protocol=5)


def world_hash(w):
    h = hashlib.sha256()
    for key in ("signal", "noise", "bg", "z", "labels", "shuffled"):
        h.update(np.ascontiguousarray(w[key]).tobytes())
    for phase in w["phases"]:
        for (a, b_), label, shuffled, cause in phase:
            h.update(a.tobytes())
            h.update(b_.tobytes())
            h.update(bytes((label, shuffled, cause)))
    for group in w["probes"]:
        for x, label, cause in group:
            h.update(x.tobytes())
            h.update(bytes((label, cause)))
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def world(seed):
    # E016-C supplies the sensor, tilt and frame law; replace its prototypes
    # and labels with the registered independent streams.
    w = c.World(seed, .65)
    streams = {i: rng(seed, i) for i in range(501, 506)}
    z = streams[501].normal(size=(28, b.R))
    w.z = z / np.linalg.norm(z, axis=1, keepdims=True) * np.sqrt(b.R)
    labels = np.empty(28, dtype=int)
    for group in GROUPS:
        labels[list(group)] = streams[502].permutation(
            np.tile(np.arange(4), len(group) // 4))
    shuffled = labels.copy()
    for group in GROUPS:
        shuffled[list(group)] = streams[505].permutation(labels[list(group)])
    order = streams[503]

    def pair(a, group):
        other = int(order.choice([v for v in group if v != a]))
        left = other if order.random() < .5 else a
        return (w.frame(left, int(w.rng.integers(0, 4))),
                w.frame(a, int(w.rng.integers(0, 4))))

    phases = []
    for group in GROUPS:
        rows = []
        for _ in range(32):
            for v in order.permutation(group):
                a = int(v)
                rows.append((pair(a, group), int(labels[a]), int(shuffled[a]), a))
        phases.append(rows)
    rows = []
    for _ in range(32):
        for group in GROUPS[:2]:
            for v in order.permutation(group):
                a = int(v)
                rows.append((pair(a, group), int(labels[a]), int(shuffled[a]), a))
    phases.append(rows)
    training_rng = w.rng
    w.rng = streams[504]
    probes = [[(w.frame(a, int(w.rng.integers(4, 6))), int(labels[a]), a)
               for a in group for _ in range(16)] for group in GROUPS]
    w.rng = training_rng
    for group in GROUPS:
        assert np.all(np.bincount(labels[list(group)], minlength=4) == len(group)//4)
    train = {pair[1].tobytes() for phase in phases for pair, _, _, _ in phase}
    frozen = [x.tobytes() for group in probes for x, _, _ in group]
    assert len(set(frozen)) == len(frozen) and not train.intersection(frozen)
    # All generator states, actual queue, and frozen probes are retained in
    # snapshots. No generator object is passed to the learner.
    tilt_rng = rng(seed, 201)
    tilt_rng.normal(size=(b.R, b.D-b.R))
    return dict(seed=seed, signal=w.signal, noise=w.noise, bg=w.bg, z=w.z,
                labels=labels, shuffled=shuffled, phases=phases, probes=probes,
                rng_states={"sensor": w.rng.bit_generator.state,
                            "tilt": tilt_rng.bit_generator.state,
                            "e016_order": w.order_rng.bit_generator.state,
                            "e016_break": w.break_rng.bit_generator.state,
                            "streams": {i: g.bit_generator.state for i, g in streams.items()}})


class Control:
    """Specified elementary controls, with no phase or cause inputs."""
    def __init__(self, method):
        self.method = method
        self.counts = np.zeros(4)
        self.exact = {}
        self.xx = np.eye(b.D)
        self.xy = np.zeros((b.D, 4))
        self.weights = np.zeros((b.D, 4))
        self.pairs = self.updates = 0

    def predict(self, x):
        if not self.counts.sum():
            return None
        if self.method == "exact":
            return self.exact.get(x.tobytes())
        if self.method == "frequency":
            return int(np.argmax(self.counts))
        return int(np.argmax(x @ self.weights))

    def observe_pair(self, first, second, outcome=None):
        pred = self.predict(second)
        self.pairs += 1
        if outcome is not None:
            self.counts[outcome] += 1
            if self.method == "exact":
                self.exact.setdefault(second.tobytes(), outcome)
            if self.method == "ridge":
                self.xx += np.outer(second, second)
                self.xy[:, outcome] += second
                self.weights = np.linalg.solve(self.xx, self.xy)
            self.updates += 1
        return pred


def model_for(method):
    if method in ("temporal", "raw", "whiten"):
        return b.Learner(method)
    return Control(method)


def oracle(w, group, x):
    # Exact Gaussian mixture likelihood of the available second frame.
    s, n = w["signal"], w["noise"]
    cov = .12**2 * (s @ s.T) + 1.4**2 * (n @ n.T)
    inv = np.linalg.inv(cov)
    ids = np.asarray(group)
    means = np.asarray([s @ w["z"][a] + 1.8 * n @ w["bg"][j]
                        for a in ids for j in (4, 5)])
    delta = x - means
    logp = -.5 * np.einsum("ij,jk,ik->i", delta, inv, delta)
    p = np.exp(logp - logp.max()).reshape(len(ids), 2).sum(axis=1)
    votes = np.bincount(w["labels"][ids], weights=p, minlength=4)
    return int(np.argmax(votes))


def probe_predictions(model, w, group, privileged=False):
    rows = w["probes"][group]
    return [oracle(w, GROUPS[group], x) if privileged else model.predict(x)
            for x, _, _ in rows]


def accuracy(pred, w, group):
    return sum(p == y for p, (_, y, _) in zip(pred, w["probes"][group])) / len(pred)


def event(model, w, cursor, mode="correct"):
    phase, pos = cursor
    pair, label, shuffled, cause = w["phases"][phase][pos]
    first, second = pair
    pred = model.predict(second)
    outcome = label if mode == "correct" else shuffled if mode == "shuffled" else None
    model.observe_pair(first, second, outcome)
    return dict(phase=phase, pos=pos, cause=cause, label=label, prediction=pred)


def replay_digest(model, w, phase, start, count):
    h = hashlib.sha256()
    for pos in range(start, start + count):
        row = event(model, w, (phase, pos))
        pair = w["phases"][phase][pos][0]
        h.update(packed((row, pair[0].tobytes(), pair[1].tobytes(), model.state())))
    return h.hexdigest()


def snapshot(path, model, w, phase):
    # Snapshot is a complete synthetic life, never a hash-only reconstruction.
    payload = dict(version=1, learner=model.state(), world=w,
                   phase=phase, cursor=(phase, len(w["phases"][phase])),
                   pending=None, queue=w["phases"][phase+1:])
    data = packed(payload)
    path.write_bytes(data)
    path.with_suffix(".sha256").write_text(digest(data) + "\n", encoding="ascii")
    return dict(file=path.name, sha256=digest(data), bytes=len(data))


def temporal_phase(seed, phase, directory):
    if phase == 0:
        w, model = world(seed), model_for("temporal")
        replay = None
    else:
        path = directory / f"phase-{phase-1}.pkl"
        data = path.read_bytes()
        assert digest(data) == path.with_suffix(".sha256").read_text().strip()
        saved = pickle.loads(data)  # Only files created by this run in its isolated directory.
        assert saved["version"] == 1 and saved["pending"] is None
        w, model = saved["world"], b.Learner.restore(saved["learner"])
        replay = saved["expected_replay"]
    rows, points = [], {}
    n = len(w["phases"][phase])
    unit = len(GROUPS[phase]) if phase < 3 else 12
    trace = hashlib.sha256()
    for pos in range(n + 1):
        if pos in [p * unit for p in POINTS]:
            groups = [phase] if phase < 3 else [0, 1]
            preds = {str(g): probe_predictions(model, w, g) for g in groups}
            points[str(pos // unit)] = dict(predictions=preds, pairs=model.pairs,
                labels=len(model.examples), cpu=time.process_time(),
                wall=time.perf_counter())
        if pos == n:
            break
        rows.append(event(model, w, (phase, pos)))
        if replay is not None and pos < 16:
            pair = w["phases"][phase][pos][0]
            trace.update(packed((rows[-1], pair[0].tobytes(), pair[1].tobytes(), model.state())))
        if pos == 15 and replay is not None:
            assert trace.hexdigest() == replay, "restart trace differs from uninterrupted clone"
    end = {str(g): probe_predictions(model, w, g)
           for g in range(min(phase + 1, 3))}
    path = directory / f"phase-{phase}.pkl"
    snap = snapshot(path, model, w, phase)
    if phase < 3:
        clone = copy.deepcopy(model)
        expected = replay_digest(clone, w, phase+1, 0, 16)
        # Add the reference to the actual snapshot and checksum the final bytes.
        saved = pickle.loads(path.read_bytes())
        saved["expected_replay"] = expected
        data = packed(saved)
        path.write_bytes(data)
        path.with_suffix(".sha256").write_text(digest(data) + "\n", encoding="ascii")
        snap.update(sha256=digest(data), bytes=len(data))
    return dict(phase=phase, rows=rows, points=points, end=end, snapshot=snap,
                stream=world_hash(w),
                targets={str(g): [y for _, y, _ in w["probes"][g]] for g in range(3)},
                restart="PASS" if replay is not None else "NOT_RUN",
                updates=model.updates, learner_bytes=len(packed(model.state())),
                cpu=time.process_time(), wall=time.perf_counter()-BOOT_WALL,
                rss=peak_working_set(), state_bytes=snap["bytes"])


def ordinary(seed, method, dev):
    w = world(seed)
    if method == "oracle":
        assert dev
        return dict(oracle={str(g): probe_predictions(None, w, g, True)
                            for g in range(3)},
                    targets={str(g): [y for _, y, _ in w["probes"][g]]
                             for g in range(3)},
                    stream=world_hash(w), cpu=time.process_time(),
                    rss=peak_working_set())
    model = model_for(method)
    phases = []
    for phase, stream in enumerate(w["phases"]):
        unit = len(GROUPS[phase]) if phase < 3 else 12
        rows, points = [], {}
        start_cpu, start_wall = time.process_time(), time.perf_counter()
        for pos in range(len(stream) + 1):
            if pos in [p * unit for p in POINTS]:
                groups = [phase] if phase < 3 else [0, 1]
                points[str(pos // unit)] = dict(
                    predictions={str(g): probe_predictions(model, w, g) for g in groups},
                    pairs=model.pairs, labels=(len(model.examples) if hasattr(model, "examples")
                                               else model.updates),
                    cpu=time.process_time(), wall=time.perf_counter()-BOOT_WALL)
            if pos < len(stream):
                rows.append(event(model, w, (phase, pos)))
        end = {str(g): probe_predictions(model, w, g)
               for g in range(min(phase + 1, 3))}
        phases.append(dict(phase=phase, rows=rows, points=points, end=end,
                           updates=model.updates,
                           learner_bytes=len(packed(model.state() if hasattr(model, "state")
                                                    else vars(model)))))
    return dict(phases=phases, stream=world_hash(w),
                targets={str(g): [y for _, y, _ in w["probes"][g]] for g in range(3)},
                cpu=time.process_time(), rss=peak_working_set(),
                state_bytes=len(packed(model.state() if hasattr(model, "state") else vars(model))))


def histories(seed):
    w = world(seed)
    arms = {}
    for target in (1, 2):
        for mode in ("fresh", "no_old_labels", "shuffled"):
            start_cpu, start_wall = time.process_time(), time.perf_counter()
            model = model_for("temporal")
            # Each arm starts with a fresh learner and its own history.
            if mode != "fresh":
                for phase in range(target):
                    for pos in range(len(w["phases"][phase])):
                        event(model, w, (phase, pos),
                              "shuffled" if mode == "shuffled" else "none")
            rows, points = [], {}
            n = len(w["phases"][target])
            unit = len(GROUPS[target])
            for pos in range(n + 1):
                if pos in [p * unit for p in POINTS]:
                    points[str(pos // unit)] = dict(
                        predictions={str(target): probe_predictions(model, w, target)},
                        pairs=model.pairs, labels=len(model.examples),
                        cpu=time.process_time()-start_cpu, wall=time.perf_counter()-start_wall)
                if pos < n:
                    rows.append(event(model, w, (target, pos)))
            arms[f"{target}:{mode}"] = dict(rows=rows, points=points,
                pairs=model.pairs, labels=len(model.examples), updates=model.updates,
                state_bytes=len(packed(model.state())))
    return dict(arms=arms, stream=world_hash(w), cpu=time.process_time(),
                rss=peak_working_set(),
                shuffled_equal={str(g): float(np.mean(w["labels"][list(group)] ==
                    w["shuffled"][list(group)])) for g, group in enumerate(GROUPS)})


INPUTS = ("experiments/DS-CONTINUOUS-LIFE/run.py",
          "experiments/DS-CONTINUOUS-LIFE/analyze.py",
          "experiments/DS-CONTINUOUS-LIFE/README.md",
          "research/POPPER-CONTINUOUS-LIFE-PROTOCOL.ru.md",
          "experiments/DS-E016-B/run.py", "experiments/DS-E016-C/run.py",
          "experiments/DS-RANK/POPPER.md", "digital_seed/lifelong.py")


def hashes():
    return {p: digest((ROOT / p).read_bytes()) for p in INPUTS}


def numpy_fingerprint():
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        np.show_config()
    return digest(buf.getvalue().encode())


def register():
    pattern = r"(^|[^0-9])121(70[0-3]|80[0-9]|81[01])([^0-9]|$)"
    proc = subprocess.run(["git", "grep", "-l", "-E", pattern, "--",
                           "*.py", "*.md", "*.json",
                           ":(exclude)research/POPPER-CONTINUOUS-LIFE-PROTOCOL.ru.md"],
                          cwd=ROOT, capture_output=True, text=True)
    if proc.returncode not in (0, 1) or proc.stdout.strip():
        raise SystemExit("Seed overlap in tracked files: " + proc.stdout[:2000])
    path = HERE / "manifest.json"
    if path.exists():
        raise SystemExit("Manifest already exists")
    write_json(path, dict(inputs=hashes(), python=sys.version, numpy=np.__version__,
        psutil=psutil.__version__,
        numpy_config_sha256=numpy_fingerprint(), dev=DEV, heldout=TEST, points=POINTS,
        methods=METHODS, rank=6, dimension=32, mixing=.65, refresh=16,
        probes_per_cause=16, presentations=32, threshold=.95, minimum=.75,
        retention_pp=5, bootstrap_seed=96199, bootstrap_repeats=10000,
        cpu_limit=LIMIT, rss_limit=RSS, margin=1.25, seed_overlap="NONE",
        command="python experiments/DS-CONTINUOUS-LIFE/run.py --run --scratch <isolated-local-directory>",
        analysis="python experiments/DS-CONTINUOUS-LIFE/analyze.py",
        gate="Each phase pooled dev accuracy >=.95 for oracle and at least one of raw/whiten/ridge; per-world scores also retained. Forecast dev CPU * 4 * 1.25 <=300 per method.",
        restart="Each temporal phase saved; next process compares first 16 events and complete states to uninterrupted clone."))


def isolated(path):
    path = path.resolve()
    if path == ROOT or ROOT in path.parents or path in ROOT.parents:
        raise SystemExit("Scratch must be outside the repository")
    if any((p / ".git").exists() for p in (path, *path.parents)):
        raise SystemExit("Scratch inside a Git worktree")
    if any(part.lower() in ("onedrive", "dropbox", "google drive", "icloud drive")
           or part.lower().startswith("onedrive - ") for part in path.parts):
        raise SystemExit("Scratch must be outside synced folders")
    path.mkdir(parents=True, exist_ok=False)
    return path


def call_worker(args, out):
    global BUDGET
    # Monitor only our own sequential worker; terminate it on a budget breach.
    if BUDGET <= .1:
        raise RuntimeError("CPU budget exhausted")
    proc = subprocess.Popen([sys.executable, str(HERE / "run.py"), *map(str, args),
                             "--output", str(out)], cwd=ROOT)
    monitor = psutil.Process(proc.pid)
    try:
        while proc.poll() is None:
            try:
                cpu = monitor.cpu_times()
                if cpu.user + cpu.system > BUDGET - .05 or monitor.memory_info().rss > RSS:
                    raise RuntimeError("Worker resource limit")
            except psutil.NoSuchProcess:
                break
            time.sleep(.05)
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    if proc.wait() != 0:
        raise RuntimeError("Worker failed")
    result = read_json(out)
    BUDGET -= result["cpu"]
    return result


def run_world(seed, method, scratch, dev, budget):
    global BUDGET
    BUDGET = budget
    directory = scratch / f"{seed}-{method}"
    directory.mkdir()
    if method != "temporal":
        return call_worker(["--worker", method, "--seed", seed,
                            *(["--dev"] if dev else [])], directory / "output.json")
    phases = []
    birth = time.perf_counter()
    cpu_offset = 0.
    for phase in range(4):
        item = call_worker(["--phase", phase, "--seed", seed, "--directory", directory],
                           directory / f"output-{phase}.json")
        for point in item["points"].values():
            point["cpu"] += cpu_offset
            point["wall"] -= birth
        cpu_offset += item["cpu"]
        phases.append(item)
    history = call_worker(["--histories", "--seed", seed], directory / "histories.json")
    return dict(phases=phases, history=history, cpu=sum(p["cpu"] for p in phases)+history["cpu"],
                rss=max(p["rss"] or 0 for p in phases+[history]))


def append_result(path, row):
    # Close each gzip member so partial results remain readable after a stop.
    with gzip.open(path, "at", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def run(scratch):
    manifest = read_json(HERE / "manifest.json")
    if (manifest["inputs"] != hashes() or manifest["python"] != sys.version
            or manifest["numpy"] != np.__version__ or manifest["psutil"] != psutil.__version__
            or manifest["numpy_config_sha256"] != numpy_fingerprint()):
        raise SystemExit("Registered inputs or environment changed")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Commit registration and executable before running")
    for path in (*INPUTS, "experiments/DS-CONTINUOUS-LIFE/manifest.json"):
        committed = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT)
        if committed.replace(b"\r\n", b"\n") != (ROOT / path).read_bytes().replace(b"\r\n", b"\n"):
            raise SystemExit("Registration must be committed: " + path)
    if (HERE / "execution.json").exists():
        raise SystemExit("Execution already recorded; preserve evidence")
    scratch = isolated(scratch)
    started = time.perf_counter()
    totals = {m: 0. for m in METHODS}
    peaks = {m: 0 for m in METHODS}
    write_json(HERE / "execution.json", dict(head=git("rev-parse", "HEAD"),
               manifest=digest((HERE / "manifest.json").read_bytes()), status="STARTED"))
    gate_rows = []
    try:
        for dev, seeds in ((True, DEV), (False, TEST)):
            for seed in seeds:
                for method in METHODS:
                    if method == "oracle" and not dev:
                        continue
                    result = run_world(seed, method, scratch, dev, LIMIT-totals[method])
                    totals[method] += result["cpu"]
                    peaks[method] = max(peaks[method], result["rss"] or 0)
                    append_result(HERE / ("dev.jsonl.gz" if dev else "heldout.jsonl.gz"),
                                  dict(seed=seed, method=method, result=result))
                    if dev:
                        gate_rows.append((method, result))
                    if totals[method] > LIMIT or peaks[method] > RSS or not result["rss"]:
                        raise RuntimeError("Measured resource limit or missing RSS")
            if dev:
                gate = {}
                for g in range(3):
                    scores = {}
                    for m in ("oracle", "raw", "whiten", "ridge"):
                        correct = []
                        for method, result in gate_rows:
                            if method != m:
                                continue
                            pred = (result["oracle"][str(g)] if m == "oracle" else
                                    result["phases"][g]["points"]["32"]["predictions"][str(g)])
                            correct.extend(p == y for p, y in zip(pred, result["targets"][str(g)]))
                        scores[m] = float(np.mean(correct))
                    gate[str(g)] = scores
                forecast = {m: t * 4 * 1.25 for m, t in totals.items()}
                passed = (all(v["oracle"] >= .95 and max(v[m] for m in ("raw", "whiten", "ridge")) >= .95
                              for v in gate.values()) and max(forecast.values()) <= LIMIT)
                write_json(HERE / "dev-gate.json", dict(pass_gate=passed, accuracy=gate,
                           cpu=totals, peak_rss=peaks, forecast_cpu=forecast))
                if not passed:
                    break
        status = "COMPLETE" if (HERE / "heldout.jsonl.gz").exists() else "STOP_DEV_GATE"
    except BaseException as exc:
        write_json(HERE / "execution-end.json", dict(status="STOP_ERROR", error=str(exc),
                   cpu=totals, peak_rss=peaks, wall=time.perf_counter()-started))
        raise
    write_json(HERE / "execution-end.json", dict(status=status, cpu=totals, peak_rss=peaks,
               wall=time.perf_counter()-started, energy="NOT_MEASURED"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--register", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--scratch", type=Path)
    p.add_argument("--worker", choices=METHODS)
    p.add_argument("--phase", type=int)
    p.add_argument("--histories", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--directory", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    if a.register:
        register()
    elif a.run and a.scratch:
        run(a.scratch)
    elif a.phase is not None:
        write_json(a.output, temporal_phase(a.seed, a.phase, a.directory))
    elif a.histories:
        write_json(a.output, histories(a.seed))
    elif a.worker:
        write_json(a.output, ordinary(a.seed, a.worker, a.dev))
    else:
        p.error("select --register or --run --scratch")


if __name__ == "__main__":
    main()
