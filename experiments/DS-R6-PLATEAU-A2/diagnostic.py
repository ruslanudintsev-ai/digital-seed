"""Frozen, evaluator-only R6 diagnostics. No world is generated on import."""
import copy
import importlib.util
from pathlib import Path
import time
from contextlib import contextmanager
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORLD = ROOT / "experiments/DS-EXPOSURE-FRONTIER/world.py"
MODEL = ROOT / "experiments/DS-ADAPTIVE-REPRESENTATION/model.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


world = load(WORLD, "locked_world")
historical = load(MODEL, "locked_r6")
POINTS = (100, 300, 1000, 5000, 10000)
GROUPS = ("combination", "primitive", "k1", "k2")


class Meter:
    def __init__(self):
        self.times = {}

    @contextmanager
    def stage(self, name):
        c, w = time.process_time(), time.perf_counter()
        try:
            yield
        finally:
            v = self.times.setdefault(name, [0., 0.])
            v[0] += time.process_time() - c
            v[1] += time.perf_counter() - w


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(x):
    require(np.isfinite(x).all(), "nonfinite values")
    return x


def fit(x, y, penalty=1.):
    x, y = finite(np.asarray(x, dtype=np.float64)), finite(np.asarray(y, dtype=np.float64))
    xm, ym = x.mean(axis=0), y.mean()
    xc = x - xm
    beta = np.linalg.solve(xc.T @ xc + penalty * np.eye(x.shape[1]), xc.T @ (y - ym))
    return finite(beta), float(ym - xm @ beta)


def score(model, x):
    return finite(x @ model[0] + model[1])


def predict(s):
    return np.where(finite(s) >= 0, 1, -1).astype(np.int8)


def ba(y, p):
    require(np.isin(y, [-1, 1]).all() and np.isin(p, [-1, 1]).all(), "invalid labels")
    require(np.any(y == 1) and np.any(y == -1), "missing class")
    return float(((p[y == 1] == 1).mean() + (p[y == -1] == -1).mean()) / 2)


def qr_positive(x):
    q, r = np.linalg.qr(x, mode="reduced")
    return q * np.where(np.diag(r) < 0, -1., 1.)


def rank(x):
    s = np.linalg.svd(x, compute_uv=False)
    return int(np.sum(s > max(x.shape) * np.finfo(np.float64).eps * s[0]))


def basis_check(b):
    u = qr_positive(b)
    require(rank(b) == 6, "B rank")
    require(np.max(np.abs(u.T @ u - np.eye(6))) <= 1e-10, "U orthogonality")
    require(np.max(np.abs(u @ u.T @ b - b)) <= 1e-8, "U span")
    return u


def maps(seed):
    out = {}
    for tag, name, d in zip(range(200, 204), ("B", "U", "b", "ab"), (6, 6, 32, 64)):
        g = world.rng(seed, tag)
        out[name] = (g.normal(0, 1 / np.sqrt(d), size=(d, 32)), g.normal(0, .1, size=32))
    return out


def check_native(live, a, b, y, idx, probe_b, c, t, last_c, last_t, last_n, rng_state):
    n = len(y)
    require(live.pairs == live.labels == n and live.n == min(n, 512), "native counters")
    xr, yr = b[idx], y[idx]
    require(np.array_equal(live.x[:live.n], xr) and np.array_equal(live.y[:live.n], yr), "reservoir rows")
    require(live.rng.bit_generator.state == rng_state, "reservoir RNG")
    errors = {}
    for name, actual, expected in (
        ("sx", live.sx, xr.sum(axis=0)), ("sy", live.sy, yr.sum()),
        ("xx", live.xx, xr.T @ xr), ("xy", live.xy, xr.T @ yr),
        ("c", live.c, c), ("t", live.t, t)):
        require(np.allclose(actual, expected, rtol=1e-10, atol=1e-8), "moment " + name)
        errors[name] = float(np.max(np.abs(actual - expected)))
    cc, tt = last_c / last_n, last_t / last_n
    e, v = np.linalg.eigh((cc + cc.T) * .5)
    w = (v * (np.maximum(e, 0) + .1)**-.5) @ v.T
    _, v = np.linalg.eigh(w @ tt @ w)
    require(np.max(np.abs(live.basis - w @ v[:, -6:])) <= 1e-8, "native B refresh")
    clone = copy.deepcopy(live)
    clone.predict(xr[0])
    xs = np.concatenate((xr, probe_b))
    native = xs @ clone.weight + clone.bias
    reconstructed = score(fit(xr @ live.basis, yr), xs @ live.basis)
    err = float(np.max(np.abs(native - reconstructed)))
    require(err <= 1e-8, "native score mismatch " + str(err))
    require(np.array_equal(predict(native), predict(reconstructed)), "native signs")
    require(np.array_equal(predict(native), [clone.predict(x) for x in xs]), "native predict signs")
    errors["score"] = err
    return errors, clone


def snapshot(live, a, b, y, idx, probes, random_maps, audit, archive, step, meter):
    """All fitting is on prefix arrays. Probe labels only enter metric computation."""
    prefix = str(step) + "/"
    with meter.stage("diagnostic_fit"):
        valid = GROUPS[:2] + ("k1",) + (("k2",) if step >= 300 else ())
        pb = np.concatenate([probes[g][0][:, 1] for g in valid])
        errors, frozen = check_native(live, a, b, y, idx, pb, *audit)
        B = live.basis.copy()
        U = basis_check(B)
        _, v = np.linalg.eigh((live.c / step + (live.c / step).T) * .5)
        P = v[:, -6:]
        H = qr_positive(world.rng(random_maps["seed"], 204).normal(size=(32, 6)))
        idx = np.asarray(idx, dtype=int)
        archive.update({prefix + k: np.asarray(val).copy() for k, val in {
            "B": B, "U": U, "P": P, "H": H, "c": live.c, "t": live.t,
            "sx": live.sx, "sy": live.sy, "xx": live.xx, "xy": live.xy,
            "reservoir_x": live.x[:live.n], "reservoir_y": live.y[:live.n],
            "reservoir_indices": idx, "weight": frozen.weight, "bias": frozen.bias,
        }.items()})
        transforms = {"B": B, "U": U, "P": P, "H": H}
        def features(aa, bb):
            return {**{k: bb @ v for k, v in transforms.items()},
                    "b": bb, "ab": np.concatenate((aa, bb), axis=1),
                    "bbdup": np.concatenate((bb, bb), axis=1) / np.sqrt(2),
                    "rot": np.concatenate(((aa+bb)/np.sqrt(2), (aa-bb)/np.sqrt(2)), axis=1),
                    "avg": (aa+bb)/np.sqrt(2)}
        f = features(a, b)
        methods = {"native": (frozen.weight.copy(), float(frozen.bias), "native")}
        spectra = {}
        for name, x in f.items():
            if name in ("B", "U", "P", "H", "b"):
                for label, rows in (("full", slice(None)), ("res", idx)):
                    methods[label + "_" + name] = (*fit(x[rows], y[rows]), name)
            elif name in ("ab", "bbdup", "rot", "avg"):
                methods["full_" + name] = (*fit(x, y), name)
        for name in ("B", "U", "b", "ab"):
            x = f[name]
            R, c = random_maps[name]
            z = x @ R + c
            for suffix, xx in (("linear", np.concatenate((x, z), axis=1)),
                               ("tanh", np.concatenate((x, np.tanh(z)), axis=1))):
                key = name + "_" + suffix
                methods["full_" + key] = (*fit(xx, y), key)
                spectra[key] = {"d": x.shape[1], "coefficients": xx.shape[1],
                                "singular_values": np.linalg.svd(xx-xx.mean(axis=0), compute_uv=False).tolist()}
            spectra[name] = {"d": x.shape[1], "coefficients": x.shape[1],
                             "singular_values": np.linalg.svd(x-x.mean(axis=0), compute_uv=False).tolist()}
        for name in ("B", "U"):
            methods["scaled_" + name] = (*fit(f[name], y, len(y)/len(idx)), name)
        def expand(ff):
            out = dict(ff)
            for name in ("B", "U", "b", "ab"):
                R, c = random_maps[name]
                z = ff[name] @ R + c
                out[name+"_linear"] = np.concatenate((ff[name], z), axis=1)
                out[name+"_tanh"] = np.concatenate((ff[name], np.tanh(z)), axis=1)
            return out
        ff = expand(f)
        def scores_for(aa, bb):
            ff = expand(features(aa, bb))
            return {key: (bb @ coef + bias if inp == "native" else score((coef, bias), ff[inp]))
                    for key, (coef, bias, inp) in methods.items()}
        train_scores = {k: (b @ co + bi if inp == "native" else score((co, bi), ff[inp]))
                        for k, (co, bi, inp) in methods.items()}
        def equal(left, right):
            err = float(np.max(np.abs(train_scores[left] - train_scores[right])))
            require(err <= 1e-8, left + " != " + right)
            require(np.array_equal(predict(train_scores[left]), predict(train_scores[right])), "control signs")
            errors[left + "_vs_" + right] = err
        equal("full_bbdup", "full_b")
        equal("full_rot", "full_ab")
        equal("native", "res_B")
        if step <= 512:
            for name in ("B", "U", "P", "H", "b"):
                equal("full_" + name, "res_" + name)
    metrics = {}
    with meter.stage("probe_evaluation"):
        for group in valid:
            frames, labels = probes[group]
            ss = scores_for(frames[:, 0], frames[:, 1])
            for left, right in (("full_bbdup", "full_b"), ("full_rot", "full_ab"), ("native", "res_B")):
                err = float(np.max(np.abs(ss[left] - ss[right])))
                require(err <= 1e-8 and np.array_equal(predict(ss[left]), predict(ss[right])), "probe control")
                errors[left + "_vs_" + right] = max(errors[left + "_vs_" + right], err)
            for key, s in ss.items():
                p = predict(s)
                archive[prefix + group + "/" + key] = p
                metrics.setdefault(group, {})[key] = ba(labels, p)
    return {"metrics": metrics, "errors": errors, "spectra": spectra, "full_n": step,
            "reservoir_n": len(idx)}


def preview(seed):
    w = world.World(seed)
    g = world.rng(seed, 4)
    early = {1: set(), 2: set()}
    for t in range(1, 301):
        k = 1 if t <= 100 else 2
        early[k].add(w.choose(g, k, range(8)))
    return early


def run_world(seed, test, save, progress):
    import pickle
    meter = Meter()
    with meter.stage("generation"):
        w = world.World(seed)
        early = preview(seed)
        raw_probes = w.probes(test)
        probes = {}
        archive = {}
        for group, (keys, examples) in raw_probes.items():
            frames = np.array([[ex[0], ex[1]] for ex in examples])
            labels = np.array([ex[2] for ex in examples], dtype=np.int8)
            if group == "combination":
                require(all(world.residue(seed, k) == (9 if test else 8) for k in keys), "combination split")
            elif group == "primitive":
                lo, hi = (112, 128) if test else (96, 112)
                require(all(all(lo <= i < hi for _, i in k) for k in keys), "primitive split")
            else:
                require(set(keys) <= early[int(group[-1])], "early probe split")
            probes[group] = (frames, labels)
            import json
            archive["probe/" + group + "/keys"] = np.array([json.dumps(k, separators=(",", ":")) for k in keys])
            archive["probe/" + group + "/y"] = labels
        del raw_probes
    live = historical.Learner("r6", seed)
    rm = maps(seed)
    rm["seed"] = seed
    a = np.empty((10000, 32))
    b = np.empty_like(a)
    y = np.empty(10000)
    online = np.empty(10000, dtype=np.int8)
    c, t = np.zeros((32, 32)), np.zeros((32, 32))
    rg = world.rng(seed, 30)
    indices = []
    actual_early = {1: set(), 2: set()}
    rows = {}
    for step in range(1, 10001):
        with meter.stage("generation"):
            first, _ = w.step()
            key, ex = first
            aa, bb = ex[0], ex[1]
            if step <= 300:
                actual_early[1 if step <= 100 else 2].add(key)
        with meter.stage("training"):
            online[step-1] = live.predict(bb)
            yy = ex[2]  # reveal only after prediction
            live.observe(aa, bb, yy)
        with meter.stage("audit"):
            a[step-1], b[step-1], y[step-1] = aa, bb, yy
            c += .5 * (np.outer(aa, aa) + np.outer(bb, bb))
            cross = np.outer(aa, bb)
            t += .5 * (cross + cross.T)
            if step <= 512:
                indices.append(step-1)
            else:
                slot = int(rg.integers(step))
                if slot < 512:
                    indices[slot] = step-1
            if step % 16 == 0:
                last_c, last_t, last_n = c.copy(), t.copy(), step
            if step == 100:
                require(actual_early[1] == early[1], "k1 preview")
            if step == 300:
                require(actual_early[2] == early[2], "k2 preview")
        if step in POINTS:
            with meter.stage("state_check"):
                before = historical.digest((live, w))
            audit = (c, t, last_c, last_t, last_n, rg.bit_generator.state)
            rows[str(step)] = snapshot(live, a[:step], b[:step], y[:step], indices,
                                       probes, rm, audit, archive, step, meter)
            with meter.stage("state_check"):
                require(before == historical.digest((live, w)), "evaluation mutated live state or RNG")
                rows[str(step)]["state_pickle_bytes"] = len(pickle.dumps(vars(live), protocol=5))
                rows[str(step)]["history_bytes_used"] = a[:step].nbytes + b[:step].nbytes + y[:step].nbytes
                rows[str(step)]["history_bytes_allocated"] = a.nbytes + b.nbytes + y.nbytes + online.nbytes
            archive["online/y"] = y[:step].astype(np.int8)
            archive["online/native"] = online[:step].copy()
            progress(archive, {"seed": seed, "position": step, "snapshots": rows,
                               "stage_cpu_wall_s": meter.times, "status": "PARTIAL"})
    archive["online/y"] = y.astype(np.int8)
    archive["online/native"] = online
    online_metrics = {}
    for lo, hi in ((0, 100), (100, 300), (300, 1000), (1000, 5000), (5000, 10000), (0, 10000)):
        online_metrics[f"{lo+1}-{hi}"] = ba(y[lo:hi], online[lo:hi])
    save(archive)
    return {"seed": seed, "snapshots": rows, "online_ba": online_metrics,
            "stage_cpu_wall_s": meter.times, "energy": "NOT_MEASURED"}
