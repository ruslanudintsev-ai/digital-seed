"""DEV-first runner and resource supervisor. Run only through the supervisor."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
import psutil
from checkpoint import digest, state
from models import METHODS, Models, configure
from world import World, hash_arrays, key_bytes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
OUT = HERE / "results"
PROBES = ("combination", "primitive", "k1", "k2")
POINTS = sorted(set(CFG["points"] + CFG["timing_points"]))


def sha(path, normalized=False):
    b = Path(path).read_bytes()
    if normalized:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_npz(path, arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def balanced(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if not np.any(y == 1) or not np.any(y == -1):
        return None
    return float(((p[y == 1] == 1).mean() + (p[y == -1] == -1).mean()) / 2)


def lock_check():
    lock = json.loads((HERE / "lock.json").read_text(encoding="utf-8"))
    for name, expected in lock["normalized_sha256"].items():
        if sha(HERE / name, True) != expected:
            raise RuntimeError("locked file changed: " + name)
    for name, expected in lock["repository_normalized_sha256"].items():
        if sha(ROOT / name, True) != expected:
            raise RuntimeError("locked repository source changed: " + name)
    if np.__version__ != CFG["numpy"] or sys.version.split()[0] != CFG["python"] or psutil.__version__ != CFG["psutil"]:
        raise RuntimeError("Python/NumPy version differs from lock")
    import torch
    if torch.__version__ != CFG["torch"]:
        raise RuntimeError("PyTorch version differs from lock")
    return sha(HERE / "lock.json", True)


def tick():
    return time.process_time(), time.perf_counter()


def elapsed(t):
    c, w = tick()
    return np.array([c-t[0], w-t[1]])


def pair(c=0., w=0.):
    return np.array([c, w], dtype=float)


def stats(y, margin, keys):
    a = np.abs(margin)
    return {"presentations": len(y), "unique_keys": len(set(keys)),
            "unique_fraction": len(set(keys))/len(keys),
            "positive": int((y == 1).sum()), "negative": int((y == -1).sum()),
            "abs_margin_mean": float(a.mean()),
            "abs_margin_quantiles": np.quantile(a, [0, .05, .25, .5, .75, .95, 1]).tolist()}


def key_array(key):
    a = np.full((3, 2), -1, dtype=np.int16)
    a[:len(key)] = key
    return a


class Life:
    def __init__(self, seed, test, max_horizon):
        self.seed, self.test = seed, test
        self.world = World(seed)
        self.models = [Models(seed)]
        self.n = 0
        self.cap = max_horizon
        self.arr = {}
        self.arr["keys"] = np.full((self.cap, 2, 3, 2), -1, dtype=np.int16)
        self.arr["y"] = np.zeros((self.cap, 2), dtype=np.int8)
        self.arr["margin"] = np.zeros((self.cap, 2))
        self.arr["pred"] = np.zeros((self.cap, 2, 4), dtype=np.int8)
        self.arr["latency_ns"] = np.zeros((self.cap, 2, 4, 2), dtype=np.uint64)
        if not test:
            self.arr["dev_z"] = np.zeros((min(10000, self.cap), 6))
        self.hashes = [hashlib.sha256(), hashlib.sha256()]
        self.cost = {k: pair() for k in ("generation", "training", "probe_generation",
                      "probes", "diagnostics", "state_hash", "copy", "save")}
        self.method_cpu = np.zeros((2, 4, 2))
        self.method_wall = np.zeros((2, 4, 2))
        self.records = []
        self.intervals = []
        self.point_costs = []
        self.pending_eval = pair()
        self.train_cum = pair()
        self.probes = None
        self.diag_coef = None
        self.validation = {}
        self.directory = OUT / ("test" if test else "dev")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.base = self.directory / str(seed)
        t = tick()
        self.probes = self.world.probes(test)
        self.cost["probe_generation"] += elapsed(t)
        for name, (keys, examples) in self.probes.items():
            frames = np.stack([[v[0], v[1]] for v in examples])
            self.arr["probe_" + name + "_keys"] = np.stack([key_array(k) for k in keys])
            self.arr["probe_" + name + "_y"] = np.array([v[2] for v in examples], dtype=np.int8)
            self.arr["probe_" + name + "_margin"] = np.array([v[4] for v in examples])
            if not test:
                z = np.stack([v[3] for v in examples])
                self.arr["probe_" + name + "_z"] = z
                zh = frames.mean(axis=1) @ self.world.q[:, :6]
                law = lambda x: x @ self.world.w + .5*np.sin(x @ self.world.u)
                sign = lambda x: np.where(x >= 0, 1, -1).astype(np.int8)
                self.arr["oracle_" + name] = sign(law(z))
                self.arr["plugin_" + name] = sign(law(zh))
                self.arr["linear_" + name] = sign(z @ (self.world.w + .5*self.world.u))
            self.arr["probe_" + name + "_frames_hash"] = np.array(hash_arrays(frames))
            self.probes[name] = (keys, frames, self.arr["probe_" + name + "_y"])

    def step(self):
        i = self.n
        t = tick()
        streams = self.world.step()
        self.cost["generation"] += elapsed(t)
        if 1000 <= i < 1016:
            (a1, b1, _, z1, _), (a2, b2, _, z2, _) = streams[0][1], streams[1][1]
            signal = self.world.q[:, :6]
            if not all(np.allclose(v1-signal@z1, v2-signal@z2, atol=1e-12, rtol=0)
                       for v1, v2 in ((a1, a2), (b1, b2))):
                raise RuntimeError("arms do not share noise")
        arms = 1 if i < 1000 else 2
        for arm in range(arms):
            key, (a, b, y, z, margin) = streams[arm]
            if arm == 0 and not self.test and i < 10000:
                self.arr["dev_z"][i] = z
            self.arr["keys"][i, arm] = key_array(key)
            self.arr["y"][i, arm] = y
            self.arr["margin"][i, arm] = margin
            h = self.hashes[arm]
            h.update(key_bytes(self.seed, key) + b"\\0")
            h.update(a.astype("<f8").tobytes() + b.astype("<f8").tobytes()
                     + z.astype("<f8").tobytes() + np.asarray([y, margin], dtype="<f8").tobytes())
            model = self.models[arm]
            preds = []
            for j, m in enumerate(METHODS):
                c = time.process_time_ns()
                w = time.perf_counter_ns()
                p = model.predict(m, a, b)
                self.arr["latency_ns"][i, arm, j, 0] = time.perf_counter_ns()-w
                self.method_cpu[arm, j, 0] += (time.process_time_ns()-c)/1e9
                self.method_wall[arm, j, 0] += self.arr["latency_ns"][i, arm, j, 0]/1e9
                preds.append(p)
            # Every prediction precedes every reveal/update.
            for j, m in enumerate(METHODS):
                c = time.process_time_ns()
                w = time.perf_counter_ns()
                model.observe(m, a, b, y)
                self.arr["latency_ns"][i, arm, j, 1] = time.perf_counter_ns()-w
                self.method_cpu[arm, j, 1] += (time.process_time_ns()-c)/1e9
                self.method_wall[arm, j, 1] += self.arr["latency_ns"][i, arm, j, 1]/1e9
            self.arr["pred"][i, arm] = preds
        if arms == 1:
            for k in ("keys", "y", "margin", "pred"):
                self.arr[k][i, 1] = self.arr[k][i, 0]
            # Prefix is physically computed once. Arm 1 hash is reconstructed
            # from the same bytes, without copying the incremental hash object.
            key, (a, b, y, z, margin) = streams[0]
            h = self.hashes[1]
            h.update(key_bytes(self.seed, key) + b"\\0")
            h.update(a.astype("<f8").tobytes() + b.astype("<f8").tobytes()
                     + z.astype("<f8").tobytes() + np.asarray([y, margin], dtype="<f8").tobytes())
        self.n += 1
        if self.n == 1000:
            t = tick()
            self.models.append(self.models[0].frozen())
            self.cost["copy"] += elapsed(t)
            if digest(self.models[0].state()) != digest(self.models[1].state()):
                raise RuntimeError("prefix clone differs")

    def diagnostic(self):
        if self.test or self.n != 10000:
            return
        z, y = self.arr["dev_z"], self.arr["y"][:10000, 0].astype(float)
        zc, yc = z-z.mean(axis=0), y-y.mean()
        coef = np.linalg.solve(zc.T @ zc + np.eye(6), zc.T @ yc)
        self.diag_coef = (coef, y.mean()-z.mean(axis=0) @ coef)
        for name in PROBES:
            zt = self.arr["probe_" + name + "_z"]
            self.arr["z_ridge_" + name] = np.where(zt @ coef + self.diag_coef[1] >= 0, 1, -1).astype(np.int8)

    def validate(self):
        from world import residue
        n = self.n
        keys = self.arr["keys"][:n]
        y = self.arr["y"][:n]
        margin = self.arr["margin"][:n]
        if not np.array_equal(keys[:1000, 0], keys[:1000, 1]) or not np.array_equal(y[:1000, 0], y[:1000, 1]):
            raise RuntimeError("prefix mismatch")
        if not np.array_equal(y, np.where(margin >= 0, 1, -1)):
            raise RuntimeError("label mismatch")
        def decode(row):
            return tuple((int(s), int(i)) for s, i in row if s >= 0)
        diverse = [decode(row) for row in keys[:, 0]]
        limited = [decode(row) for row in keys[:, 1]]
        unique = set(diverse) | set(limited)
        for k in unique:
            if not 1 <= len(k) <= 3 or any(not (0 <= s < 3 and 0 <= i < 96) for s, i in k):
                raise RuntimeError("training index leak")
            if len(k) > 1 and residue(self.seed, k) >= 8:
                raise RuntimeError("held-out combination leak")
        if any(len(k) != (1 if i < 100 else 2 if i < 300 else 3) for i, k in enumerate(diverse)):
            raise RuntimeError("phase mismatch")
        if not set(limited[1000:]).issubset(set(diverse[300:1000])):
            raise RuntimeError("limited key outside prefix")
        for key in self.probes["combination"][0]:
            if key in unique or residue(self.seed, key) != (9 if self.test else 8):
                raise RuntimeError("combination probe leak")
        lo, hi = (112, 128) if self.test else (96, 112)
        if any(not lo <= i < hi for key in self.probes["primitive"][0] for _, i in key):
            raise RuntimeError("primitive probe leak")
        for model in self.models:
            if model.models["r6"].labels != n or model.models["ridge"].n != n or any(
                model.models[m].updates != n for m in ("gru", "transformer")
            ):
                raise RuntimeError("unequal label counts")
        self.validation[str(n)] = {"split": "PASS", "prefix": "PASS", "labels": "PASS",
                                   "updates": "PASS", "unique_training_keys": len(unique)}

    def evaluate(self):
        n = self.n
        t = tick()
        self.diagnostic()
        self.cost["diagnostics"] += elapsed(t)
        t = tick()
        metrics = {}
        for arm in range(2):
            model = self.models[min(arm, len(self.models)-1)].frozen()
            for m in METHODS:
                for name, (_, frames, y) in self.probes.items():
                    p = np.concatenate([model.batch(m, frames[i:i+128]) for i in range(0, len(y), 128)])
                    tag = f"p_{n}_{arm}_{m}_{name}"
                    self.arr[tag] = p
                    metrics[f"{arm}/{m}/{name}"] = balanced(y, p)
                    if not self.test and m in ("gru", "transformer"):
                        p0 = np.concatenate([model.batch(m, frames[i:i+128], True)
                                             for i in range(0, len(y), 128)])
                        self.arr[tag+"_zero"] = p0
            del model
        self.cost["probes"] += elapsed(t)
        t = tick()
        hs = [digest(state(self.world, model)) for model in self.models]
        self.cost["state_hash"] += elapsed(t)
        record = {"point": n, "balanced": metrics, "state_sha256": hs,
                  "stream_sha256": [h.hexdigest() for h in self.hashes],
                  "method_cpu_s": self.logical(self.method_cpu).tolist(),
                  "method_wall_s": self.logical(self.method_wall).tolist(),
                  "physical_method_cpu_s": self.method_cpu.tolist(),
                  "stats": [stats(self.arr["y"][:n, a], self.arr["margin"][:n, a],
                            [tuple(map(tuple, k.tolist())) for k in self.arr["keys"][:n, a]])
                            for a in range(2)],
                  "p95_latency_ns": self.latency_p95(),
                  "updates_per_arm_method": n,
                  "buffer_bytes": {"r6_reservoir": 512*(32+1)*8,
                                   "ridge_sufficient": (32*32+2*32+2)*8},
                  "serialized_state_bytes": self.state_size(),
                  "method_state_bytes": [self.method_sizes(model) for model in self.models]}
        self.cost["state_hash"] += elapsed(t)
        self.records.append(record)

    def logical(self, a):
        b = a.copy()
        if self.n > 1000:
            # Prefix cost is separately retained at the 1k boundary.
            prefix = np.array(self.prefix_cpu if a is self.method_cpu else self.prefix_wall)
            b[1] += prefix
        elif self.n <= 1000:
            b[1] = b[0]
        return b

    def latency_p95(self):
        v = self.arr["latency_ns"][:self.n].copy()
        if self.n > 1000:
            v[:1000, 1] = v[:1000, 0]
        else:
            v[:, 1] = v[:, 0]
        return np.quantile(v, .95, axis=0).tolist()

    def state_size(self):
        from checkpoint import pack
        import json
        total = []
        for model in self.models:
            tree, arrays = pack(state(self.world, model))
            total.append(len(json.dumps(tree).encode()) + sum(v.nbytes for v in arrays.values()))
        return total

    @staticmethod
    def method_sizes(model):
        from checkpoint import pack
        sizes = {}
        for method, value in model.state().items():
            tree, arrays = pack(value)
            sizes[method] = len(json.dumps(tree).encode()) + sum(v.nbytes for v in arrays.values())
        return sizes

    def save(self):
        t = tick()
        arrays = {}
        for k, v in self.arr.items():
            if k in ("keys", "y", "margin", "pred", "latency_ns"):
                arrays[k] = v[:self.n]
            elif k == "dev_z":
                arrays[k] = v[:min(self.n, 10000)]
            else:
                arrays[k] = v
        write_npz(self.base.with_suffix(".npz"), arrays)
        saved = elapsed(t)
        self.cost["save"] += saved
        self.point_costs.append({"point": self.n, "eval_cpu_wall_s": self.pending_eval.tolist(),
                                 "save_cpu_wall_s": saved.tolist()})
        meta = {"seed": self.seed, "test": self.test, "position": self.n,
                "records": self.records, "intervals": self.intervals, "point_costs": self.point_costs,
                "validation": self.validation,
                "cost_cpu_wall_s": {k: v.tolist() for k, v in self.cost.items()},
                "raw_sha256": sha(self.base.with_suffix(".npz"))}
        write_json(self.base.with_suffix(".json"), meta)

    def run_to(self, horizon, check):
        for point in POINTS:
            if point <= self.n or point > horizon:
                continue
            start = self.n
            t = tick()
            gen_before = self.cost["generation"].copy()
            while self.n < point:
                self.step()
                if self.n % 32 == 0:
                    check()
            duration = elapsed(t)
            self.train_cum += duration
            self.cost["training"] += duration - (self.cost["generation"]-gen_before)
            self.intervals.append({"start": start, "end": point,
                                   "cpu_wall_s": duration.tolist()})
            if point == 1000:
                self.prefix_cpu = self.method_cpu[0].copy()
                self.prefix_wall = self.method_wall[0].copy()
            if point in CFG["points"]:
                e = tick()
                if point >= 10000:
                    self.validate()
                self.evaluate()
                self.pending_eval = elapsed(e)
            else:
                self.pending_eval = pair()
            self.save()
            check()
            yield point

class BudgetStop(RuntimeError):
    pass


def prior():
    return pair(float(os.environ.get("FRONTIER_PRIOR_CPU", 0)),
                float(os.environ.get("FRONTIER_PRIOR_WALL", 0)))


def used():
    start = float(os.environ.get("FRONTIER_START", time.perf_counter()))
    return prior() + pair(time.process_time(), time.perf_counter()-start)


def check(mode):
    u = used()
    cap = CFG["total_cpu_s"] if mode == "test" else CFG["dev_cpu_s"]
    wallcap = CFG["total_wall_s"] if mode == "test" else CFG["dev_wall_s"]
    if u[0] >= cap or u[1] >= wallcap:
        raise BudgetStop("CPU/wall limit reached: " + repr(u.tolist()))
    info = psutil.Process().memory_info()
    peak = max(info.rss, getattr(info, "peak_wset", 0))
    if peak > CFG["rss_bytes"]:
        raise BudgetStop("RSS limit exceeded: " + str(peak))


def rates(lives):
    prefix, split = [], []
    boundaries = set([128, 512, 1000, 2000, 5000, 10000, 15000, 30000])
    for life in lives:
        acc = pair()
        start = 0
        local_pre, local_split = [], []
        for it in life.intervals:
            acc += np.array(it["cpu_wall_s"])
            end = it["end"]
            if end in boundaries:
                rate = acc / (end-start)
                (local_pre if end <= 1000 else local_split).append(rate)
                acc, start = pair(), end
        prefix.extend(local_pre[-2:])
        split.extend(local_split[-2:])
    pre = np.max(prefix, axis=0) if prefix else None
    post = np.max(split, axis=0) if split else None
    if pre is not None and post is None:
        post = 2*pre
    return pre, post


def forecast(lives, horizon, mode="dev"):
    pre, post = rates(lives)
    if pre is None:
        return None
    evals, saves = [], []
    for l in lives:
        for x in l.point_costs:
            if x["point"] in CFG["points"]:
                evals.append(np.array(x["eval_cpu_wall_s"]))
            saves.append((x["point"], np.array(x["save_cpu_wall_s"])))
    ev = np.max(evals, axis=0) if evals else pair(1, 1)
    save_base = np.max([s for _, s in saves], axis=0) if saves else pair(.1, .1)
    measured_pos = max([p for p, _ in saves], default=1000)
    points = [p for p in POINTS if p <= horizon]
    def remaining(pos):
        train = max(0, 1000-pos) * pre + max(0, horizon-max(1000, pos)) * post
        future = [p for p in points if p > pos]
        ne = sum(p in CFG["points"] for p in future)
        # Scale the measured save cost with output length and include clone,
        # diagnostic fit, and initialization allowance.
        saving = sum((save_base * (1 + p / max(10000, measured_pos)) for p in future), start=pair())
        return train + ne*ev + saving + pair(2, 2)
    dev_left = sum((remaining(l.n) for l in lives), start=pair())
    if mode == "dev":
        test_left = 8*remaining(0) + pair(8, 8)
        current = used()
        reserve = CFG["reserve"]
        return {"horizon": horizon, "used_cpu_wall_s": current.tolist(),
                "prefix_rate_cpu_wall_s": pre.tolist(), "split_rate_cpu_wall_s": post.tolist(),
                "max_eval_cpu_wall_s": ev.tolist(), "max_save_cpu_wall_s": save_base.tolist(),
                "projected_dev_cpu_wall_s": (current+reserve*dev_left).tolist(),
                "projected_total_cpu_wall_s": (current+reserve*(dev_left+test_left)).tolist()}
    raise ValueError(mode)


def fits(f):
    return (max(f["projected_dev_cpu_wall_s"]) <= CFG["dev_cpu_s"] and
            max(f["projected_total_cpu_wall_s"]) <= CFG["total_cpu_s"])


def run_dev():
    lock = lock_check()
    lives = [Life(s, False, 30000) for s in CFG["dev_seeds"]]
    forecasts = []
    def gate(horizon):
        f = forecast(lives, horizon)
        if f is not None:
            forecasts.append({"positions": [l.n for l in lives], **f})
            write_json(OUT/"dev"/"forecasts.json", forecasts)
        return f
    try:
        for life in lives:
            for point in life.run_to(10000, lambda: check("dev")):
                if point >= 128:
                    f = gate(10000)
                    if not fits(f):
                        raise BudgetStop("10k full-set forecast exceeds budget")
        if not all(l.n == 10000 for l in lives):
            raise RuntimeError("incomplete dev")
        def score(l, point, arm, method):
            r = next(r for r in l.records if r["point"] == point)
            return r["balanced"][f"{arm}/{method}/combination"]
        means = {}
        for m in METHODS:
            for arm in range(2):
                vals = [score(l, 10000, arm, m) for l in lives]
                means[f"{arm}/{m}"] = None if any(v is None for v in vals) else float(np.mean(vals))
        learnable = any(v is not None and v > .55 for v in means.values())
        gains = {}
        for m in METHODS:
            a = [score(l, 5000, 0, m) for l in lives]
            b = [score(l, 10000, 0, m) for l in lives]
            gains[m] = None if None in a or None in b else float(np.mean(b)-np.mean(a))
        wants_extension = any(gains[m] is not None and gains[m] >= .02 and
                              means[f"0/{m}"] is not None and means[f"0/{m}"] < .95 for m in METHODS)
        f10 = gate(10000)
        f30 = gate(30000) if wants_extension and learnable else None
        horizon = 30000 if f30 is not None and fits(f30) else 10000
        if not learnable or not fits(f10):
            decision = {"status": "UNRESOLVED", "reason": "no dev learnability" if not learnable
                        else "10k budget forecast", "test_allowed": False}
        else:
            if horizon == 30000:
                for life in lives:
                    for _ in life.run_to(30000, lambda: check("dev")):
                        f = gate(30000)
                        if not fits(f):
                            raise BudgetStop("30k actual progress exceeds full-set forecast")
            final = gate(horizon)
            decision = {"status": "READY" if fits(final) else "UNRESOLVED",
                        "test_allowed": fits(final), "horizon": horizon,
                        "forecast": final}
        decision.update({"lock_sha256": lock, "dev_means_10k": means, "diverse_gain_5k_10k": gains,
                         "extension_quality_gate": wants_extension, "forecast_10k": f10,
                         "forecast_30k": f30, "dev_raw_sha256": {
                             str(l.seed): sha(l.base.with_suffix(".npz")) for l in lives}})
        write_json(OUT/"decision.json", decision)
    except BudgetStop as e:
        for life in lives:
            if life.n:
                life.save()
        write_json(OUT/"decision.json", {"status": "UNRESOLVED", "test_allowed": False,
                   "reason": str(e), "lock_sha256": lock, "positions": [l.n for l in lives]})
        raise


def committed(path):
    rel = path.relative_to(ROOT).as_posix()
    result = subprocess.run(["git", "show", "HEAD:" + rel], cwd=ROOT, capture_output=True, check=True)
    if result.stdout.replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
        raise RuntimeError("must commit before test: " + rel)


def run_test():
    lock = lock_check()
    decision_path = OUT/"decision.json"
    committed(decision_path)
    committed(HERE/"lock.json")
    committed(OUT/"resource_dev.json")
    d = json.loads(decision_path.read_text(encoding="utf-8"))
    if not d["test_allowed"] or d["lock_sha256"] != lock or d["horizon"] not in (10000, 30000):
        raise RuntimeError("test not authorized by frozen dev decision")
    for seed, expected in d["dev_raw_sha256"].items():
        path = OUT/"dev"/(seed+".npz")
        if sha(path) != expected:
            raise RuntimeError("dev raw changed")
        committed(path)
    for seed in CFG["test_seeds"]:
        check("test")
        life = Life(seed, True, d["horizon"])
        try:
            for point in life.run_to(d["horizon"], lambda: check("test")):
                pass
        except BudgetStop:
            if life.n:
                life.save()
            raise


def worker(mode):
    configure()
    status = {"mode": mode, "status": "PASS"}
    try:
        committed(HERE/"lock.json")
        if mode == "check":
            lock_check()
            import unittest
            import test_frontier
            suite = unittest.defaultTestLoader.loadTestsFromModule(test_frontier)
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            status["child_cpu_s"] = test_frontier.CHILD_CPU
            if not result.wasSuccessful():
                raise RuntimeError("protocol tests failed")
        elif mode == "dev":
            run_dev()
        elif mode == "test":
            run_test()
        elif mode == "report":
            import summarize
            summarize.main()
    except BaseException as e:
        status.update(status="UNRESOLVED" if isinstance(e, BudgetStop) else "FAIL",
                      error=repr(e), traceback=traceback.format_exc())
        raise
    finally:
        status["cpu_s"] = time.process_time() + status.get("child_cpu_s", 0)
        status["wall_s"] = time.perf_counter()-float(os.environ["FRONTIER_START"])
        write_json(OUT/("worker_"+mode+".json"), status)


def supervise(mode):
    OUT.mkdir(exist_ok=True)
    lock_check()
    prev = pair()
    if mode in ("dev", "test"):
        for name in (("check",) if mode == "dev" else ("check", "dev")):
            p = OUT/("resource_"+name+".json")
            r = json.loads(p.read_text(encoding="utf-8"))
            if r["status"] != "PASS":
                raise RuntimeError("previous phase not successful: " + name)
            prev += np.array([r["cpu_s"], r["wall_s"]])
    if mode == "report":
        for name in ("check", "dev", "test"):
            p = OUT/("resource_"+name+".json")
            if p.exists():
                r = json.loads(p.read_text(encoding="utf-8"))
                prev += np.array([r["cpu_s"], r["wall_s"]])
    if (OUT/("resource_"+mode+".json")).exists():
        raise RuntimeError("phase already recorded; no unregistered reruns")
    if mode == "test":
        committed(OUT/"decision.json")
        d = json.loads((OUT/"decision.json").read_text(encoding="utf-8"))
        if not d.get("test_allowed"):
            raise RuntimeError("test not allowed")
    env = os.environ.copy()
    start = time.perf_counter()
    env.update(FRONTIER_PRIOR_CPU=str(prev[0]), FRONTIER_PRIOR_WALL=str(prev[1]),
               FRONTIER_START=str(start), PYTHONDONTWRITEBYTECODE="1")
    cap = CFG["total_cpu_s"] if mode in ("test", "report") else CFG["dev_cpu_s"]
    wallcap = CFG["total_wall_s"] if mode in ("test", "report") else CFG["dev_wall_s"]
    child = subprocess.Popen([sys.executable, "-B", str(HERE/"run.py"), "_worker", mode],
                             cwd=HERE, env=env)
    peak, seen, stopped = 0, {}, None
    while child.poll() is None:
        try:
            proc = psutil.Process(child.pid)
            for p in [proc] + proc.children(recursive=True):
                try:
                    mem = p.memory_info()
                    peak = max(peak, mem.rss, getattr(mem, "peak_wset", 0))
                    ct = p.cpu_times()
                    seen[p.pid] = max(seen.get(p.pid, 0), ct.user+ct.system)
                except psutil.NoSuchProcess:
                    pass
            if peak > CFG["rss_bytes"] or prev[0]+sum(seen.values()) >= cap or prev[1]+time.perf_counter()-start >= wallcap:
                stopped = "supervisor CPU/wall/RSS limit"
                for p in reversed(proc.children(recursive=True)):
                    p.kill()
                proc.kill()
                break
        except psutil.NoSuchProcess:
            pass
        time.sleep(.2)
    code = child.wait()
    wp = OUT/("worker_"+mode+".json")
    wr = json.loads(wp.read_text(encoding="utf-8")) if wp.exists() else {}
    cpu = max(sum(seen.values()), wr.get("cpu_s", 0)) + time.process_time()
    wall = time.perf_counter()-start
    status = "PASS" if code == 0 and not stopped and wr.get("status") == "PASS" else "UNRESOLVED"
    result = {"phase": mode, "status": status, "exit_code": code, "cpu_s": cpu, "wall_s": wall,
              "peak_worker_rss_bytes": peak, "prior_cpu_wall_s": prev.tolist(), "stop_reason": stopped,
              "worker_status": wr.get("status"), "lock_sha256": sha(HERE/"lock.json", True)}
    write_json(OUT/("resource_"+mode+".json"), result)
    print(json.dumps(result, indent=2))
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "dev", "test", "report", "_worker"])
    parser.add_argument("mode", nargs="?", choices=["check", "dev", "test", "report"])
    args = parser.parse_args()
    if args.action == "_worker":
        worker(args.mode)
    else:
        supervise(args.action)


