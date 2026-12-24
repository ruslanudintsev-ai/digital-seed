"""DEV-only bounded exposure ladder. No heldout entry point."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from digital_seed.lifelong import peak_working_set
spec = importlib.util.spec_from_file_location("continuous", ROOT / "experiments/DS-CONTINUOUS-LIFE/run.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
b, c = old.b, old.c
SEEDS = tuple(range(122700, 122704))
LEVELS = (32, 64, 128)
METHODS = ("temporal", "second_ridge", "temporal_ridge")
POINTS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
GROUPS = old.GROUPS
CPU_LIMIT = 300
RSS_LIMIT = 512 * 1024**2
INPUTS = ("experiments/DS-LIFE-EXPOSURE-FEASIBILITY/run.py",
          "experiments/DS-LIFE-EXPOSURE-FEASIBILITY/analyze.py",
          "experiments/DS-LIFE-EXPOSURE-FEASIBILITY/PROTOCOL.md",
          "experiments/DS-CONTINUOUS-LIFE/run.py", "experiments/DS-E016-B/run.py",
          "experiments/DS-E016-C/run.py", "digital_seed/lifelong.py")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def hashes():
    return {p: sha((ROOT / p).read_bytes()) for p in INPUTS}


def make_world(seed):
    # Same law and independent streams as continuous-life, extended to 128.
    w = c.World(seed, .65)
    streams = {i: old.rng(seed, i) for i in range(501, 506)}
    z = streams[501].normal(size=(28, b.R))
    w.z = z / np.linalg.norm(z, axis=1, keepdims=True) * np.sqrt(b.R)
    labels = np.empty(28, dtype=int)
    for group in GROUPS:
        labels[list(group)] = streams[502].permutation(np.tile(np.arange(4), len(group)//4))
    order = streams[503]

    def pair(a, group):
        other = int(order.choice([v for v in group if v != a]))
        left = other if order.random() < .5 else a
        return (w.frame(left, int(w.rng.integers(0, 4))),
                w.frame(a, int(w.rng.integers(0, 4))))

    phases = []
    for group in GROUPS:
        rows = []
        for _ in range(128):
            for v in order.permutation(group):
                a = int(v)
                rows.append((pair(a, group), int(labels[a]), a))
        phases.append(rows)
    rows = []
    for _ in range(128):
        for group in GROUPS[:2]:
            for v in order.permutation(group):
                a = int(v)
                rows.append((pair(a, group), int(labels[a]), a))
    phases.append(rows)
    w.rng = streams[504]
    probes = [[(w.frame(a, int(w.rng.integers(4, 6))), int(labels[a]))
               for a in group for _ in range(16)] for group in GROUPS]
    training = {pair[1].tobytes() for phase in phases for pair, _, _ in phase}
    frozen = [x.tobytes() for group in probes for x, _ in group]
    assert len(set(frozen)) == len(frozen) and not training.intersection(frozen)
    for group in GROUPS:
        assert np.all(np.bincount(labels[list(group)], minlength=4) == len(group)//4)
    h = hashlib.sha256()
    for phase in phases:
        for (x, y), label, cause in phase:
            h.update(x.tobytes()); h.update(y.tobytes()); h.update(bytes((label, cause)))
    for group in probes:
        for x, label in group:
            h.update(x.tobytes()); h.update(bytes((label,)))
    return phases, probes, h.hexdigest()


class Ridge:
    """Primal ridge, with optional identical E016-B unsupervised basis."""
    def __init__(self, temporal):
        self.encoder = b.Learner("temporal") if temporal else None
        self.raw = []
        self.labels = []
        self.pairs = 0
        d = b.R if temporal else b.D
        self.xx = np.eye(d)
        self.xy = np.zeros((d, 4))
        self.weights = None

    def rebuild(self):
        basis = self.encoder.basis
        x = np.asarray(self.raw).reshape(-1, b.D) @ basis
        self.xx = np.eye(b.R) + x.T @ x
        self.xy = x.T @ np.eye(4)[self.labels]
        self.weights = None

    def observe_pair(self, first, second, outcome):
        if self.encoder is not None:
            # No labels enter the unsupervised representation.
            self.encoder.observe_pair(first, second, None)
        self.pairs += 1
        self.raw.append(second.copy())
        self.labels.append(outcome)
        if self.encoder is not None and self.pairs % b.REFRESH == 0:
            self.rebuild()
        else:
            x = second if self.encoder is None else second @ self.encoder.basis
            self.xx += np.outer(x, x)
            self.xy[:, outcome] += x
            self.weights = None

    def predict_many(self, xs):
        if not self.labels:
            return [None] * len(xs)
        if self.weights is None:
            self.weights = np.linalg.solve(self.xx, self.xy)
        x = np.asarray(xs)
        if self.encoder is not None:
            x = x @ self.encoder.basis
        return np.argmax(x @ self.weights, axis=1).tolist()

    def state(self):
        return dict(encoder=None if self.encoder is None else self.encoder.state(),
                    raw=self.raw, labels=self.labels, pairs=self.pairs,
                    xx=self.xx, xy=self.xy, weights=self.weights)


def life(seed, method, level, world):
    phases, probes, stream_hash = world
    model = b.Learner("temporal") if method == "temporal" else Ridge(method == "temporal_ridge")
    start = time.process_time()
    wall = time.perf_counter()
    checkpoints = []
    total = 0
    for phase in range(4):
        unit = len(GROUPS[phase]) if phase < 3 else sum(map(len, GROUPS[:2]))
        seen = list(range(min(phase+1, 3)))
        rows = phases[phase][:level*unit]
        for pos in range(len(rows)+1):
            if pos % unit == 0 and pos//unit in POINTS:
                predictions = {}
                for g in seen:
                    xs = [x for x, _ in probes[g]]
                    predictions[str(g)] = ([model.predict(x) for x in xs] if method == "temporal"
                                           else model.predict_many(xs))
                checkpoints.append(dict(phase=phase, point=pos//unit, pairs=total+pos,
                    predictions=predictions, cpu=time.process_time()-start,
                    wall=time.perf_counter()-wall))
            if pos < len(rows):
                pair, label, _ = rows[pos]
                model.observe_pair(*pair, label)
        total += len(rows)
    import pickle
    state = model.state()
    size = len(pickle.dumps(state, protocol=5))
    return dict(seed=seed, method=method, level=level, stream_sha256=stream_hash,
        targets=[[y for _, y in group] for group in probes], checkpoints=checkpoints,
        pairs=total, state_bytes=size, cpu=time.process_time()-start,
        wall=time.perf_counter()-wall, rss=peak_working_set())


def append(path, row):
    with gzip.open(path, "at", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")


def worker(seed, method, out):
    world = make_world(seed)
    for level in LEVELS:
        append(out, life(seed, method, level, world))


def register():
    import platform
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        np.show_config()
    path = HERE / "manifest.json"
    if path.exists():
        raise SystemExit("Manifest exists")
    dump(path, dict(inputs=hashes(), seeds=SEEDS, levels=LEVELS, methods=METHODS,
        points=POINTS, python=sys.version, numpy=np.__version__, psutil=psutil.__version__,
        numpy_config_sha256=sha(buf.getvalue().encode()), platform=platform.platform(),
        cpu_limit=CPU_LIMIT, rss_limit=RSS_LIMIT, blas_threads=1,
        gate="All four worlds, all three initial phases at final checkpoint >=95%, and maximum drop from each initial endpoint at subsequent checkpoints <=5 pp.",
        sustained="First of two consecutive checkpoints >=95% within a phase; report confirmation and right censoring.",
        accounting="One pair = two frames and one label. Separate continuous life per level. 4/8/16 causes then return A+B. Prefixes within each phase; 128 rounds maximum. Probes never train.",
        state="Pickle protocol 5 bytes of complete learner state at life end; process peak RSS includes generator and evaluator. CPU budget per method across all seeds and levels, including worker startup and generation.",
        command="python experiments/DS-LIFE-EXPOSURE-FEASIBILITY/run.py --run",
        energy="NOT_MEASURED"))


def run():
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        np.show_config()
    if (manifest["inputs"] != hashes() or manifest["python"] != sys.version or
        manifest["numpy"] != np.__version__ or manifest["psutil"] != psutil.__version__ or
        manifest["numpy_config_sha256"] != sha(buf.getvalue().encode())):
        raise SystemExit("Registered inputs or environment changed")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Commit protocol before execution")
    for p in (*INPUTS, "experiments/DS-LIFE-EXPOSURE-FEASIBILITY/manifest.json"):
        committed = subprocess.check_output(["git", "show", "HEAD:"+p], cwd=ROOT)
        if committed.replace(b"\r\n", b"\n") != (ROOT/p).read_bytes().replace(b"\r\n", b"\n"):
            raise SystemExit("Uncommitted input: "+p)
    if (HERE / "execution.json").exists():
        raise SystemExit("Execution already started")
    dump(HERE / "execution.json", dict(head=git("rev-parse", "HEAD"),
        manifest_sha256=sha((HERE/"manifest.json").read_bytes()), status="STARTED"))
    totals = {m: 0. for m in METHODS}
    peaks = {m: 0 for m in METHODS}
    status = "COMPLETE"
    reason = None
    try:
        for method in METHODS:
            for seed in SEEDS:
                out = HERE / "dev.jsonl.gz"
                proc = subprocess.Popen([sys.executable, str(HERE/"run.py"), "--worker", method,
                                         "--seed", str(seed)], cwd=ROOT, stdout=subprocess.PIPE, text=True)
                monitor = psutil.Process(proc.pid)
                breach = None
                while proc.poll() is None:
                    try:
                        ct = monitor.cpu_times()
                        cpu = ct.user + ct.system
                        rss = monitor.memory_info().rss
                        peaks[method] = max(peaks[method], rss)
                        if totals[method]+cpu >= CPU_LIMIT-.1 or rss >= RSS_LIMIT:
                            breach = "RESOURCE_LIMIT"
                            proc.kill()
                            break
                    except psutil.NoSuchProcess:
                        break
                    time.sleep(.05)
                meter, _ = proc.communicate()
                # Worker reports complete life CPU. Monitor provides a conservative
                # startup-inclusive estimate when the worker is interrupted.
                if breach:
                    totals[method] += cpu
                    raise RuntimeError(breach)
                if proc.returncode:
                    raise RuntimeError("worker exit "+str(proc.returncode))
                # Windows retains process accounting until handle close only.
                # Worker writes its own process lifetime usage separately.
                totals[method] += json.loads(meter)["cpu"]
                if totals[method] > CPU_LIMIT:
                    raise RuntimeError("CPU_LIMIT")
    except BaseException as exc:
        status, reason = "STOP_PARTIAL", str(exc)
    dump(HERE/"execution-end.json", dict(status=status, reason=reason, cpu=totals,
        peak_sampled_rss=peaks, energy="NOT_MEASURED"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--register", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--worker", choices=METHODS)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    if a.register:
        register()
    elif a.run:
        run()
    elif a.worker and a.seed in SEEDS:
        worker(a.seed, a.worker, HERE/"dev.jsonl.gz")
        print(json.dumps(dict(cpu=time.process_time())))
    else:
        p.error("select --register or --run")

