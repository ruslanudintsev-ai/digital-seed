"""Isolated RGB temporal learner and procedural evaluation. No core integration."""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
from datetime import datetime, timezone
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV = 97100
SEEDS = tuple(range(97200, 97212))
D, R = 48, 12
METHODS = ("temporal", "shuffled", "raw")
CONDITIONS = ("warm", "fresh", "unrelated")
SHAPES = ("circle", "square", "triangle", "diamond")

def utc():
    return datetime.now(timezone.utc).isoformat()

def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def sensor(pixels):
    """Fixed 4x4 spatial mean pooling of 16x16 RGB, channel scale to [-1,1]."""
    x = np.asarray(pixels["rgb"], dtype=float)
    if pixels["width"] != 16 or pixels["height"] != 16 or x.shape != (16,16,3):
        raise ValueError("expected 16x16 RGB")
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 255:
        raise ValueError("invalid RGB")
    return (x.reshape(4,4,4,4,3).mean(axis=(1,3)).reshape(D) / 127.5) - 1

def render(rng, shape, held=False, unrelated=False):
    yy, xx = np.mgrid[:16,:16]
    cx, cy = rng.uniform(4.5, 10.5, 2)
    radius = rng.uniform(2.4, 3.8)
    x, y = (xx-cx)/radius, (yy-cy)/radius
    if unrelated:
        mask = (abs(x) < .28) | (abs(y) < .28) if shape == 0 else ((abs(x) < .28) & (abs(y) < 1.3)) | ((abs(y) < .28) & (abs(x) < 1.3))
        if shape == 0:
            mask = abs(x) < .35
    elif shape == 0:
        mask = x*x + y*y <= 1
    elif shape == 1:
        mask = (abs(x) <= .87) & (abs(y) <= .87)
    elif shape == 2:
        mask = (y >= -1) & (y <= 1) & (abs(x) <= (y+1)/2)
    else:
        mask = abs(x) + abs(y) <= 1.2
    bg = rng.uniform(175, 235, 3)
    color = rng.uniform(15, 145, 3)
    image = np.broadcast_to(bg, (16,16,3)).copy()
    if held:
        image += ((xx-7.5)/7.5)[...,None] * rng.uniform(-18,18,3)
    image[mask] = color
    image += rng.normal(0, 2, image.shape)
    rgb = np.clip(np.rint(image), 0, 255).astype(int).tolist()
    return {"width":16,"height":16,"rgb":rgb}

class Learner:
    """E016-B covariance mechanism, shared episodic nearest-neighbor memory."""
    def __init__(self, method):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.cov = np.zeros((D,D))
        self.cross = np.zeros((D,D))
        self.basis = np.eye(D) if method == "raw" else np.eye(D)[:,:R]
        self.n = 0
        self.examples = []
        self.current = None

    def pair(self, a, b):
        a, b = sensor(a), sensor(b)
        if self.method != "raw":
            self.cov += (np.outer(a,a) + np.outer(b,b)) * .5
            self.cross += (np.outer(a,b) + np.outer(b,a)) * .5
        self.n += 1
        if self.method != "raw" and self.n % 32 == 0:
            v, u = np.linalg.eigh(self.cov / self.n)
            w = (u * (v.clip(0) + .05)**-.5) @ u.T
            _, z = np.linalg.eigh(w @ (self.cross / self.n) @ w)
            self.basis = w @ z[:,-R:]

    def observe(self, pixels):
        self.current = sensor(pixels)

    def nearest(self):
        if self.current is None or not self.examples:
            return None, float("inf")
        x = np.asarray([v for v, _ in self.examples])
        delta = (x - self.current) @ self.basis
        distances = np.mean(delta * delta, axis=1)
        i = int(np.argmin(distances))
        return self.examples[i][1], float(distances[i])

    def respond(self, threshold):
        label, distance = self.nearest()
        return label if distance <= threshold else None

    def feedback(self, label):
        if self.current is None or not isinstance(label, str):
            raise ValueError("observation and string feedback required")
        self.examples.append((self.current.copy(), label))

    def snapshot(self):
        return dict(version=1, method=self.method, n=self.n, cov=self.cov.tolist(),
                    cross=self.cross.tolist(), basis=self.basis.tolist(),
                    examples=[(x.tolist(), y) for x,y in self.examples],
                    current=None if self.current is None else self.current.tolist())

    @classmethod
    def restore(cls, s):
        if s["version"] != 1:
            raise ValueError("version")
        m = cls(s["method"])
        m.n = s["n"]
        for key in ("cov", "cross", "basis"):
            setattr(m, key, np.asarray(s[key]))
        m.examples = [(np.asarray(x), y) for x,y in s["examples"]]
        m.current = None if s["current"] is None else np.asarray(s["current"])
        return m

def pretrain(m, seed, condition):
    if condition == "fresh":
        return
    rng = np.random.default_rng(seed + 100000 if condition == "unrelated" else seed)
    pairs = []
    for _ in range(128):
        s = int(rng.integers(0,4))
        pairs.append((render(rng,s,unrelated=condition=="unrelated"),
                      render(rng,s,unrelated=condition=="unrelated")))
    # Shuffling within the same stream preserves frame marginals.
    order = np.roll(np.arange(len(pairs)), 1) if m.method == "shuffled" else np.arange(len(pairs))
    for i, j in enumerate(order):
        m.pair(pairs[i][0], pairs[j][1])

def trial(seed, method, condition, threshold, random_labels=False):
    start, cpu = time.perf_counter(), time.process_time()
    rng = np.random.default_rng(seed + 200000)
    labels = ["circle", "square", "triangle", "diamond"]
    if random_labels:
        labels = ["token-" + str(x) for x in rng.permutation(1000000)[:4]]
    m = Learner(method)
    pretrain(m, seed, condition)
    def query(shape, held=True):
        m.observe(render(rng,shape,held=held))
        return m.respond(threshold)
    def teach(shape):
        m.observe(render(rng,shape))
        prediction = m.respond(threshold)
        m.feedback(labels[shape])
        return prediction
    initial = query(0, False)
    feedback_response = teach(0)
    circle1 = [query(0) for _ in range(12)]
    unknown1 = [query(1) for _ in range(12)]
    for _ in range(3):
        teach(0)
    circle4 = [query(0) for _ in range(12)]
    unknown4 = [query(2) for _ in range(12)]
    teach(1)
    retained = [query(0) for _ in range(12)]
    square = [query(1) for _ in range(12)]
    before = [query(0), query(1), query(2)]
    with tempfile.TemporaryDirectory(prefix="ds-e017a-") as td:
        p = Path(td)/"synthetic.json"
        state = m.snapshot()
        write(p, state)
        restored = Learner.restore(json.loads(p.read_text(encoding="utf-8")))
        identical = json.dumps(restored.snapshot(), sort_keys=True) == json.dumps(state, sort_keys=True)
        if not identical:
            raise AssertionError("checkpoint mismatch")
        size = p.stat().st_size
        # Identical probes, no learning on either side of restart.
        probes = [render(rng,s,held=True) for s in (0,1,2)]
        expected, actual = [], []
        for p in probes:
            m.observe(p)
            restored.observe(p)
            expected.append(m.respond(threshold))
            actual.append(restored.respond(threshold))
        if expected != actual:
            raise AssertionError("restart changed response")
    def rate(xs, y):
        return sum(x == y for x in xs)/len(xs)
    return dict(seed=seed, method=method, condition=condition, random_labels=random_labels,
                initial_unknown=initial is None, feedback_response=feedback_response,
                circle1=rate(circle1,labels[0]), unknown1=rate(unknown1,None),
                circle4=rate(circle4,labels[0]), unknown4=rate(unknown4,None),
                retained=rate(retained,labels[0]), square=rate(square,labels[1]),
                restart_equal=identical and expected==actual, restart_responses=actual,
                expected_labels=labels[:2], pairs=m.n, examples=len(m.examples),
                state_bytes=size, cpu=time.process_time()-cpu, wall=time.perf_counter()-start)

def calibrate():
    # Dev only. Maximize balanced correct-known and unknown rejection.
    result = {}
    for method in METHODS:
        m = Learner(method)
        pretrain(m, DEV, "warm")
        rng = np.random.default_rng(DEV+300000)
        m.observe(render(rng,0))
        m.feedback("opaque")
        known, unknown = [], []
        for _ in range(64):
            m.observe(render(rng,0,held=True))
            known.append(m.nearest()[1])
            m.observe(render(rng,int(rng.integers(1,4)),held=True))
            unknown.append(m.nearest()[1])
        candidates = sorted(set(known+unknown))
        threshold = max(candidates, key=lambda t: (sum(v <= t for v in known) + sum(v > t for v in unknown), -t))
        result[method] = threshold
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if args.dev:
        print(json.dumps(calibrate(), sort_keys=True))
        return
    if not args.run:
        p.error("choose --dev or --run")
    out = HERE / "results.json"
    if out.exists():
        raise SystemExit("results already exist; use an isolated copy for reproduction")
    thresholds = json.loads((HERE/"thresholds.json").read_text(encoding="utf-8"))
    if thresholds != calibrate():
        raise AssertionError("dev calibration mismatch")
    sha = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    write(HERE/"execution-start.json", dict(utc=utc(), git=sha, seeds=SEEDS, dev=DEV,
          inputs={f:digest(HERE/f) for f in ("run.py","PROTOCOL.md","thresholds.json","test_experiment.py")}))
    rows = [trial(seed, method, condition, thresholds[method], random_labels)
            for seed in SEEDS for method in METHODS for condition in CONDITIONS
            for random_labels in (False, True)]
    write(out, rows)
    write(HERE/"end.json", dict(utc=utc(), results_sha256=digest(out)))
if __name__ == "__main__":
    main()
