"""Bounded synthetic E018 pilot. No persistent or external learner is used."""
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import gzip
import hashlib
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEV = tuple(range(91000, 91003))
TEST = tuple(range(92000, 92006))
MODES = ("shift", "scale", "joint")
METHODS = ("temporal", "shuffled", "pca", "static", "one_scale", "rgb")
BUDGETS = (0, 60, 240)
Y, X = np.mgrid[:48, :48].astype(np.float32)
START = time.process_time()
WALL = time.perf_counter()


def guard():
    if time.process_time() - START > 290:
        raise RuntimeError("CPU budget reached; remaining comparisons NOT_RUN")


def rng(seed, tag):
    return np.random.default_rng(np.random.SeedSequence([seed, tag]))


def shape_mask(c, x, y):
    r2 = x*x + y*y
    if c == 0:
        return r2 <= 1
    if c == 1:
        return (abs(x) <= .9) & (abs(y) <= .9)
    if c == 2:
        return abs(x) + abs(y) <= 1.25
    if c == 3:
        return (y >= -.95) & (y <= 1) & (abs(x) <= (y+.95)*.59)
    if c == 4:
        return (r2 <= 1.25) & (r2 >= .36)
    if c == 5:
        return (r2 <= 1) & ~((x > -.1) & (abs(y) < .51))
    if c == 6:
        return (abs(x) <= .92) & (abs(y) <= .92) & ((x < -.24) | (y > .24))
    if c == 7:
        return ((abs(x) <= .94) & (y >= -.95) & (y <= -.28)) | (
            (abs(x) <= .34) & (y >= -.28) & (y <= .96))
    if c == 8:
        return ((abs(x) <= .33) & (abs(y) <= 1)) | (
            (abs(y) <= .33) & (abs(x) <= 1))
    return (abs(x) <= .92) & (abs(y) <= .92) & (
        (abs(x) >= .47) | (abs(y) >= .47))


def shape_factors():
    axis = np.linspace(-1.5, 1.5, 401)
    xx, yy = np.meshgrid(axis, axis)
    # Equal continuous area, with a base equivalent circle radius of 4.2 pixels.
    return [4.2 * np.sqrt(np.pi / (shape_mask(c, xx, yy).mean() * 3**2))
            for c in range(10)]


def background(seed, world):
    r = rng(seed, 10 + world)
    phase = r.uniform(0, 2*np.pi, 3)
    if world == 0:
        tex = 5*np.sin(X*.19+phase[0]) + 4*np.cos(Y*.23+phase[1])
    else:
        tex = 5*np.sin((X+Y)*.26+phase[0]) + 4*np.cos((X-Y)*.18+phase[2])
    color = r.uniform(-5, 5, 3).astype(np.float32)
    return (204 + tex[..., None] + color).astype(np.float32)


def render(c, x, y, scale, bg, noise, factors):
    f = factors[c]*scale
    mask = shape_mask(c, (X-x)/f, (Y-y)/f)
    a = bg.copy()
    a[mask] = (61, 68, 65)
    a += noise.normal(0, 2.5, a.shape).astype(np.float32)
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def train_stream(seed, world, factors):
    r = rng(seed, 20 + world)
    bg = background(seed, world)
    paths = []
    for _ in range(4):
        x, y = r.uniform(18, 29, 2)
        s = r.uniform(.88, 1.12)
        path = []
        for t in range(12):
            if t:
                x, y = np.clip([x, y] + r.uniform(-1.5, 1.5, 2), 16, 31)
                s = np.clip(s + r.uniform(-.025, .025), .85, 1.15)
            # Shared across all shapes for this trajectory and time.
            path.append((x, y, s, bg + r.uniform(-3, 3)))
        paths.append(path)
    classes = range(world*5, world*5+5)
    order = [(p, c) for p in range(4) for c in classes]
    r.shuffle(order)
    moving, static = [], []
    for p, c in order:
        x0, y0, s0, _ = paths[p][0]
        for x, y, s, b in paths[p]:
            moving.append(render(c, x, y, s, b, r, factors))
            static.append(render(c, x0, y0, s0, b, r, factors))
    return np.stack(moving), np.stack(static)


def eval_images(seed, world, factors, on_b=False):
    # Every shape receives the same sampled query trajectories and backgrounds.
    r = rng(seed, 40 + world + 10*int(on_b))
    bg = background(seed, 1 if on_b else world)
    classes = range(world*5, world*5+5)
    support = []
    for c in classes:
        for _ in range(4):
            support.append(render(c, 23.5, 23.5, 1, bg, r, factors))
    queries = {}
    for mode in MODES:
        paths = []
        for _ in range(32):
            x, y = r.uniform(19, 28, 2)
            if mode in ("shift", "joint"):
                x, y = r.choice([0, 1], 2)
                x = r.uniform(10, 15) if x == 0 else r.uniform(32, 37)
                y = r.uniform(10, 15) if y == 0 else r.uniform(32, 37)
            s = 1.
            if mode in ("scale", "joint"):
                s = r.uniform(.65, .75) if r.integers(2) == 0 else r.uniform(1.3, 1.5)
            paths.append((x, y, s, bg + r.uniform(-3, 3)))
        queries[mode] = np.stack([
            render(c, x, y, s, b, r, factors)
            for c in classes for x, y, s, b in paths])
    return np.stack(support), queries


def filters(n):
    a = rng(18018, n).normal(size=(n, 9)).astype(np.float32)
    a -= a.mean(axis=1, keepdims=True)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


F8, F16 = filters(8), filters(16)
INITIAL = np.linalg.qr(rng(18019, 0).normal(size=(144, 16)))[0]


def features(images, one=False):
    out = []
    weights = F16 if one else F8
    for start in range(0, len(images), 16):
        a = images[start:start+16].astype(np.float32).mean(axis=3) / 255
        edge = np.concatenate((a[:, 0], a[:, -1], a[:, 1:-1, 0], a[:, 1:-1, -1]), axis=1)
        a -= np.median(edge, axis=1)[:, None, None]
        parts = []
        for d in ((1,) if one else (1, 2)):
            patches = np.stack([a[:, 2+dy*d:46+dy*d, 2+dx*d:46+dx*d]
                                for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=-1)
            z = np.maximum(patches @ weights.T, 0)
            z = z.reshape(len(a), 22, 2, 22, 2, -1).mean(axis=(2, 4))
            bins = np.array_split(np.arange(22), 3)
            parts.extend(z[:, i[:, None], j, :].mean(axis=(1, 2))
                         for i in bins for j in bins)
        # Scale, block, channel order.
        out.append(np.stack(parts, axis=1).reshape(len(a), 144))
    return np.concatenate(out).astype(np.float64)


class Projector:
    """Sufficient statistics only. Inputs contain no labels or boundaries."""
    def __init__(self):
        self.n = 0
        self.sum = np.zeros(144)
        self.xx = np.zeros((144, 144))
        self.dd = np.zeros((144, 144))
        self.last = None
        self.projection = INITIAL.copy()
        self.mean = np.zeros(144)
        self.rank = 0

    def update(self, f, pca=False):
        if not len(f):
            return
        chain = f if self.last is None else np.vstack((self.last, f))
        delta = np.diff(chain, axis=0)
        self.dd += delta.T @ delta
        self.sum += f.sum(axis=0)
        self.xx += f.T @ f
        self.n += len(f)
        self.last = f[-1].copy()
        self.mean = self.sum / self.n
        cov = self.xx/self.n - np.outer(self.mean, self.mean)
        vals, vecs = np.linalg.eigh((cov+cov.T)/2)
        valid = vals > 1e-8
        self.rank = int(valid.sum())
        if self.rank < 16:
            raise RuntimeError(f"FAIL covariance rank {self.rank} < 16")
        if pca:
            self.projection = vecs[:, -16:]
        else:
            white = vecs[:, valid] / np.sqrt(vals[valid]+1e-4)
            d = white.T @ self.dd @ white / max(1, self.n-1)
            _, dirs = np.linalg.eigh((d+d.T)/2)
            self.projection = white @ dirs[:, :16]

    def encode(self, f):
        return (f-self.mean) @ self.projection


def normalized(images):
    """RGB-only contrast centroid and RMS radius; bilinear, zero contrast outside."""
    out = []
    for image in images:
        a = image.astype(np.float32)
        edge = np.concatenate((a[0], a[-1], a[1:-1, 0], a[1:-1, -1]))
        a -= np.median(edge, axis=0)
        w = np.maximum(np.abs(a).mean(axis=2)-20, 0)
        total = float(w.sum())
        if total <= 0:
            out.append(a.reshape(-1))
            continue
        cx, cy = float((w*X).sum()/total), float((w*Y).sum()/total)
        radius = max(1e-6, float(np.sqrt((w*((X-cx)**2+(Y-cy)**2)).sum()/total)))
        sx = cx + (X-23.5)*radius/3.5
        sy = cy + (Y-23.5)*radius/3.5
        x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
        fx, fy = sx-x0, sy-y0
        b = np.zeros((48, 48, 3), dtype=np.float32)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            ix, iy = x0+dx, y0+dy
            valid = (ix >= 0) & (ix < 48) & (iy >= 0) & (iy < 48)
            weight = (fx if dx else 1-fx)*(fy if dy else 1-fy)
            b[valid] += a[iy[valid], ix[valid]] * weight[valid, None]
        out.append(b.reshape(-1)/255)
    return np.stack(out).astype(np.float32)


def nearest(support, labels, query):
    d = ((query*query).sum(axis=1)[:, None] + (support*support).sum(axis=1)[None, :]
         - 2*query @ support.T)
    idx = d.argmin(axis=1)
    return labels[idx], np.maximum(d[np.arange(len(idx)), idx], 0)


def pack(images):
    return {"two": features(images), "one": features(images, True),
            "rgb": normalized(images)}


def eval_pack(seed, factors):
    packed = {}
    for world in (0, 1):
        s, q = eval_images(seed, world, factors)
        packed[world] = (pack(s), {m: pack(q[m]) for m in MODES})
    s, q = eval_images(seed, 0, factors, on_b=True)
    packed["zero"] = (pack(s), {m: pack(q[m]) for m in MODES})
    return packed


# Generator classes 0..4 and 5..9 are mapped to disjoint evaluator labels.
LABELS = np.array([0, 1, 2, 3, 8, 4, 5, 6, 7, 9])


def eval_state(data, method, state, budget, fresh):
    key = "rgb" if method == "rgb" else "one" if method == "one_scale" else "two"

    def encode(p):
        return p[key] if method == "rgb" else state.encode(p[key])

    records = []
    for phase in (3, 4):
        ss, ll = [], []
        for world in (0, 1):
            idx = [i for i in range(5*4) if i//4 < phase]
            ss.append(encode(data[world][0])[idx])
            ll.extend([int(LABELS[world*5+i//4]) for i in idx])
        support, labels = np.concatenate(ss), np.array(ll)
        for mode in MODES:
            for world in (0, 1):
                query = encode(data[world][1][mode])
                pred, dist = nearest(support, labels, query)
                truth = np.repeat(LABELS[world*5:world*5+5], 32)
                records.append(dict(method=method, budget=budget, fresh=fresh,
                                    phase=phase, mode=mode, domain="AB"[world],
                                    truth=truth.tolist(), pred=pred.tolist(), dist=dist.tolist()))
            if budget == 0 and not fresh:
                # Old A classes under B rendering, with A labels only.
                idx = [i for i in range(20) if i//4 < phase]
                support0 = encode(data[0][0])[idx]
                labels0 = np.repeat(LABELS[:phase], 4)
                pred, dist = nearest(support0, labels0, encode(data["zero"][1][mode]))
                records.append(dict(method=method, budget=budget, fresh=fresh,
                                    phase=phase, mode=mode, domain="A_on_B",
                                    truth=np.repeat(LABELS[:5], 32).tolist(),
                                    pred=pred.tolist(), dist=dist.tolist()))
    return records


def positive(seed, factors):
    result = {}
    for world in (0, 1):
        support, queries = eval_images(seed, world, factors)
        labels = np.repeat(np.arange(4), 4)
        refs = normalized(support[:16])
        for mode in ("shift", "scale"):
            p, _ = nearest(refs, labels, normalized(queries[mode][:128]))
            result[f"{'AB'[world]}_{mode}"] = float(np.mean(p == np.repeat(np.arange(4), 32)))
    return result


def timed_features(images, static):
    result = {}
    for name, batch, one in (("two", images, False), ("one", images, True),
                             ("static", static, False)):
        t = time.process_time()
        result[name] = (features(batch, one), time.process_time()-t)
        guard()
    return result


def update_state(state, method, f, feature_seconds):
    t = time.process_time()
    state.update(f, pca=(method == "pca"))
    elapsed = time.process_time()-t
    guard()
    return elapsed + feature_seconds


def checkpoint_check(state, data, method):
    blob = pickle.dumps(state, protocol=5)
    restored = pickle.loads(blob)
    key = "one" if method == "one_scale" else "two"
    a = state.encode(data[0][0][key])
    b = restored.encode(data[0][0][key])
    qa = state.encode(data[0][1]["joint"][key][:12])
    qb = restored.encode(data[0][1]["joint"][key][:12])
    pa, _ = nearest(a, np.arange(len(a)), qa)
    pb, _ = nearest(b, np.arange(len(b)), qb)
    if not np.array_equal(pa, pb) or not np.array_equal(a, b):
        raise RuntimeError("FAIL checkpoint equality")
    return len(blob)


def run_pair(seed, factors):
    states = {m: Projector() for m in METHODS if m != "rgb"}
    fresh = {m: Projector() for m in states}
    cost_a = {m: 0. for m in METHODS}
    cost_b = {(m, f): 0. for m in METHODS for f in (False, True)}
    key = lambda m: "one" if m == "one_scale" else "static" if m == "static" else "two"
    moving, static = train_stream(seed, 0, factors)
    ft = timed_features(moving, static)
    order_a = rng(seed, 70).permutation(240)
    for m, state in states.items():
        f, seconds = ft[key(m)]
        if m == "shuffled":
            f = f[order_a]
        cost_a[m] = update_state(state, m, f, seconds)
    del moving, static, ft

    # All A states are frozen before B is generated or exchanged.
    data = eval_pack(seed, factors)
    records, costs, checkpoints = [], [], []
    for budget in BUDGETS:
        guard()
        if budget:
            if budget == 60:
                moving, static = train_stream(seed, 1, factors)
                order_b = np.concatenate((rng(seed, 71).permutation(60),
                                          60+rng(seed, 72).permutation(180)))
            lo, hi = (0, 60) if budget == 60 else (60, 240)
            ft = timed_features(moving[lo:hi], static[lo:hi])
            for m in states:
                f, seconds = ft[key(m)]
                if m == "shuffled":
                    # Reorder only the already available segment.
                    f = f[order_b[lo:hi]-lo]
                for is_fresh, state in ((False, states[m]), (True, fresh[m])):
                    cost_b[m, is_fresh] += update_state(state, m, f, seconds)
            del ft
            if budget == 240:
                del moving, static
        for m in METHODS:
            for is_fresh in (False, True):
                state = None if m == "rgb" else (fresh[m] if is_fresh else states[m])
                if state is not None:
                    size = checkpoint_check(state, data, m)
                    checkpoints.append(dict(method=m, budget=budget, fresh=is_fresh,
                                            bytes=size, equal=True, rank=state.rank,
                                            frames=state.n))
                records.extend(eval_state(data, m, state, budget, is_fresh))
                costs.append(dict(method=m, budget=budget, fresh=is_fresh,
                                  a_cpu=0. if is_fresh else cost_a[m],
                                  b_cpu=cost_b[m, is_fresh],
                                  a_frames=0 if is_fresh or m == "rgb" else 240,
                                  b_frames=budget, b_labels_per_class=4))
    return records, costs, checkpoints


def known_labels(phase, zero=False):
    return set(range(phase)) | (set() if zero else set(range(4, 4+phase)))


def threshold_key(r):
    return "|".join(map(str, (r["method"], r["budget"], r["fresh"], r["phase"],
                              r["mode"], "zero" if r["domain"] == "A_on_B" else "joint")))


def calibrate(records):
    distances = {}
    for r in records:
        known = known_labels(r["phase"], r["domain"] == "A_on_B")
        vals = [d for y, d in zip(r["truth"], r["dist"]) if y in known]
        distances.setdefault(threshold_key(r), []).extend(vals)
    return {k: float(np.percentile(v, 95)) for k, v in distances.items()}


def auc(unknown, known):
    ordered = np.sort(known)
    left = np.searchsorted(ordered, unknown, side="left")
    right = np.searchsorted(ordered, unknown, side="right")
    return float(np.mean((left+right)/2) / len(ordered))


def summarize(records, thresholds):
    rows = []
    for r in records:
        known = known_labels(r["phase"], r["domain"] == "A_on_B")
        y, p, d = map(np.asarray, (r["truth"], r["pred"], r["dist"]))
        mask = np.isin(y, list(known))
        threshold = thresholds[threshold_key(r)]
        rejected = d > threshold
        open_pred = np.where(rejected, -1, p)
        open_truth = np.where(mask, y, -1)
        # Unknown classes each retain equal weight in balanced accuracy.
        balanced = np.mean([np.mean(open_pred[y == c] == open_truth[y == c])
                            for c in np.unique(y)])
        rows.append({k: r[k] for k in ("method", "budget", "fresh", "phase", "mode", "domain")}
                    | dict(known=float(np.mean(p[mask] == y[mask])),
                           open_balanced=float(balanced),
                           unknown_reject=float(np.mean(rejected[~mask])),
                           false_reject=float(np.mean(rejected[mask])),
                           auc=auc(d[~mask], d[mask]), threshold=threshold))
    return rows


def get(rows, method, budget=0, fresh=False, phase=4, mode="joint", domain="B", metric="known"):
    return next(r[metric] for r in rows if
                (r["method"], r["budget"], r["fresh"], r["phase"], r["mode"], r["domain"])
                == (method, budget, fresh, phase, mode, domain))


def gates(pairs):
    def vals(method, **kw):
        return np.array([get(p["metrics"], method, **kw) for p in pairs])
    temporal = vals("temporal")
    diffs = {m: temporal-vals(m) for m in ("shuffled", "pca", "rgb", "one_scale", "static")}
    retention = vals("temporal", domain="A")-vals("temporal", budget=240, domain="A")
    warm = vals("temporal", budget=240)-vals("temporal", budget=240, fresh=True)
    conditions = {
        "temporal_vs_shuffled": bool(diffs["shuffled"].mean() >= .05-1e-12 and (diffs["shuffled"] > 0).sum() >= 4),
        "temporal_vs_pca": bool(diffs["pca"].mean() >= .05-1e-12 and (diffs["pca"] > 0).sum() >= 4),
        "rgb_gap": bool(diffs["rgb"].mean() >= -.03-1e-12),
        "retention": bool(retention.mean() <= .02+1e-12),
        "second_scale": bool(diffs["one_scale"].mean() > 0),
        "warm_vs_fresh": bool(warm.mean() >= .02-1e-12 and (warm > 0).sum() >= 4),
    }
    return dict(cajal_pass=all(conditions[k] for k in
                              ("temporal_vs_shuffled", "temporal_vs_pca", "rgb_gap", "retention")),
                conditions=conditions, frozen_differences={k: v.tolist() for k, v in diffs.items()},
                retention_drop=retention.tolist(), warm_fresh_difference=warm.tolist())


def paired_results(pair):
    rows, costs = pair["metrics"], pair["costs"]
    contrasts, targets = [], []
    for budget in BUDGETS:
        for metric in ("known", "open_balanced"):
            for domain in ("A", "B"):
                for fresh in (False, True):
                    a = get(rows, "temporal", budget=budget, fresh=fresh, domain=domain, metric=metric)
                    b = get(rows, "shuffled", budget=budget, fresh=fresh, domain=domain, metric=metric)
                    contrasts.append(dict(kind="temporal_minus_shuffled", budget=budget, metric=metric,
                                          domain=domain, fresh=fresh, difference=a-b))
                for m in METHODS:
                    a = get(rows, m, budget=budget, domain=domain, metric=metric)
                    b = get(rows, m, budget=budget, fresh=True, domain=domain, metric=metric)
                    contrasts.append(dict(kind="warm_minus_fresh", method=m, budget=budget,
                                          metric=metric, domain=domain, difference=a-b))
    for m in METHODS:
        for fresh in (False, True):
            hit = next((b for b in BUDGETS if get(rows, m, budget=b, fresh=fresh) >= .80), None)
            cost = next((c for c in costs if (c["method"], c["budget"], c["fresh"]) == (m, hit, fresh)), None)
            targets.append(dict(method=m, fresh=fresh, target=.80, first_budget=hit,
                                b_cpu=None if cost is None else cost["b_cpu"],
                                prior_a_cpu=None if cost is None else cost["a_cpu"],
                                prior_a_frames=None if cost is None else cost["a_frames"]))
    return contrasts, targets


def peak_rss():
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t) for n in ("peak", "working", "qpeak", "q",
                                                   "npeak", "n", "page", "peakpage")]
            c = Counters()
            c.cb = ctypes.sizeof(c)
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            fn = kernel.K32GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            if fn(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return c.peak
        else:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    except (OSError, AttributeError, ImportError):
        pass
    return None


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def verify_lock():
    lock = json.loads((ROOT/"lock.json").read_text(encoding="utf-8-sig"))
    for name, digest in lock["sha256"].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Preregistration hash mismatch: {name}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    verify_lock()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/"results.json").exists() or (out/"raw.json.gz").exists():
        raise SystemExit("Output exists; use --out with a new directory")
    factors = shape_factors()
    result = dict(status="RUNNING", dev_positive={}, pairs=[], energy="NOT_MEASURED",
                  environment=dict(python=platform.python_version(), numpy=np.__version__,
                                   platform=platform.platform()))
    raw = dict(dev={}, test={})
    try:
        for seed in DEV:
            result["dev_positive"][seed] = positive(seed, factors)
            guard()
        positive_means = {mode: float(np.mean([v[f"{w}_{mode}"] for v in
                          result["dev_positive"].values() for w in "AB"]))
                          for mode in ("shift", "scale")}
        result["dev_positive_means"] = positive_means
        if min(positive_means.values()) < .90:
            result["status"] = "FAIL_DEV_POSITIVE_STOP"
            return
        dev_records = []
        for seed in DEV:
            records, costs, checkpoints = run_pair(seed, factors)
            raw["dev"][seed] = records
            dev_records.extend(records)
            guard()
        thresholds = calibrate(dev_records)
        result["thresholds"] = thresholds
        for seed in TEST:
            records, costs, checkpoints = run_pair(seed, factors)
            raw["test"][seed] = records
            pair = dict(seed=seed, metrics=summarize(records, thresholds),
                        costs=costs, checkpoints=checkpoints)
            pair["contrasts"], pair["targets"] = paired_results(pair)
            result["pairs"].append(pair)
            guard()
        result["gates"] = gates(result["pairs"])
        result["status"] = "PASS" if result["gates"]["cajal_pass"] else "FAIL"
    except Exception as exc:
        result["status"] = "FAIL_OR_STOP"
        result["error"] = repr(exc)
        raise
    finally:
        result["resources"] = dict(cpu_seconds=time.process_time()-START,
                                   wall_seconds=time.perf_counter()-WALL,
                                   peak_rss_bytes=peak_rss(),
                                   process_count=1, blas_threads=1)
        with gzip.open(out/"raw.json.gz", "wt", encoding="utf-8") as f:
            json.dump(raw, f, separators=(",", ":"))
        write_json(out/"results.json", result)
        print(result["status"], result["resources"], flush=True)


if __name__ == "__main__":
    main()
