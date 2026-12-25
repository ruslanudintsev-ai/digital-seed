"""Independent read-only POPPER recalculation from NPZ and recorded timings."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
METHODS = ("r6", "ridge", "gru", "transformer")
PROBES = ("combination", "primitive", "k1", "k2")
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf8"))


def accuracy(y, p):
    assert len(y) == len(p) and set(np.unique(y)) == {-1, 1}
    assert set(np.unique(p)) <= {-1, 1}
    return sum(np.count_nonzero((y == c) & (p == c)) / np.count_nonzero(y == c)
               for c in (-1, 1)) / 2


def agg(v):
    return dict(n=len(v), mean=float(np.mean(v)), worlds=v)


def diff(a, b):
    v = [float(x-y) for x, y in zip(a, b)]
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    ids = rng.integers(0, len(v), (CFG["bootstrap_repeats"], len(v)))
    return dict(**agg(v), ci95=np.quantile(np.asarray(v)[ids].mean(axis=1), [.025, .975]).tolist())


def key(row):
    return tuple((int(s), int(i)) for s, i in row if s >= 0)


def residue(seed, k):
    raw = json.dumps([seed, k], separators=(",", ":")).encode("ascii")
    return int.from_bytes(hashlib.sha256(raw).digest(), "big") % 10


def audit(group, summary):
    data, metas = [], []
    for path in sorted((OUT/group).glob("[0-9]*.json")):
        meta = json.loads(path.read_text(encoding="utf8"))
        raw = path.with_suffix(".npz")
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == meta["raw_sha256"]
        with np.load(raw, allow_pickle=False) as f:
            d = {k: f[k] for k in f.files}
        assert np.array_equal(d["y"], np.where(d["margin"] >= 0, 1, -1))
        for field in ("keys", "y", "margin", "pred"):
            assert np.array_equal(d[field][:1000, 0], d[field][:1000, 1])
        keys = [[key(r) for r in d["keys"][:, a]] for a in range(2)]
        assert set(keys[1][1000:]) <= set(keys[0][300:1000])
        for k in set(keys[0]) | set(keys[1]):
            assert all(0 <= s < 3 and 0 <= i < 96 for s, i in k)
            assert len(k) == 1 or residue(meta["seed"], k) < 8
        for row in d["probe_combination_keys"]:
            assert residue(meta["seed"], key(row)) == (8 if group == "dev" else 9)
        lo, hi = (96, 112) if group == "dev" else (112, 128)
        assert all(lo <= i < hi for row in d["probe_primitive_keys"] for _, i in key(row))
        assert all(r["stream_sha256"][0] == r["stream_sha256"][1]
                   for r in meta["records"] if r["point"] <= 1000)
        data.append(d)
        metas.append(meta)
    assert [m["seed"] for m in metas] == CFG[group+"_seeds"]
    points = [r["point"] for r in metas[0]["records"]]
    assert all([r["point"] for r in m["records"]] == points for m in metas)
    def values(t, a, m, p, suffix=""):
        return [float(accuracy(d["probe_"+p+"_y"], d[f"p_{t}_{a}_{m}_{p}{suffix}"])) for d in data]
    def compare(actual, expected):
        if isinstance(expected, dict):
            assert set(actual) == set(expected), (set(actual), set(expected))
            for k in expected:
                compare(actual[k], expected[k])
        elif isinstance(expected, list):
            assert len(actual) == len(expected)
            for x, y in zip(actual, expected):
                compare(x, y)
        elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
            assert abs(actual-expected) < 1e-11, (actual, expected)
        else:
            assert actual == expected, (actual, expected)
    checks = 0
    def check(section, k, val):
        nonlocal checks
        try:
            compare(summary[section][k], val)
        except AssertionError as exc:
            raise AssertionError((group, section, k, str(exc))) from exc
        checks += 1
    for t in points:
        for a in range(2):
            for m in METHODS:
                for p in PROBES:
                    v = values(t, a, m, p)
                    check("scores", f"{t}/{a}/{m}/{p}", agg(v))
                    for i, meta in enumerate(metas):
                        rec = next(r for r in meta["records"] if r["point"] == t)
                        assert abs(rec["balanced"][f"{a}/{m}/{p}"]-v[i]) < 1e-12
                    if group == "dev" and m in ("gru", "transformer"):
                        check("diagnostics", f"{t}/{a}/{m}/{p}/zero_first", agg(values(t,a,m,p,"_zero")))
                check("prequential", f"{t}/{a}/{m}", agg([
                    float(accuracy(d["y"][:t,a], d["pred"][:t,a,METHODS.index(m)])) for d in data]))
            for p in PROBES:
                for m, n in itertools.combinations(METHODS, 2):
                    check("pair_differences", f"{t}/{a}/{p}/{n}-{m}", diff(values(t,a,n,p),values(t,a,m,p)))
            for m in METHODS:
                for p, base in (("k1",100),("k2",300)):
                    if t >= base:
                        v = diff(values(t,a,m,p), values(base,a,m,p))
                        v["loss_over_5pp"] = v["mean"] < -.05
                        check("retention_change", f"{t}/{a}/{m}/{p}", v)
        for m in METHODS:
            for p in PROBES:
                check("diverse_minus_limited", f"{t}/{m}/{p}", diff(values(t,0,m,p),values(t,1,m,p)))
    for start, end in ((1000,10000),(5000,10000),(10000,30000)):
        if start in points and end in points:
            for a,m,p in itertools.product(range(2),METHODS,PROBES):
                check("gains", f"{start}-{end}/{a}/{m}/{p}", diff(values(end,a,m,p),values(start,a,m,p)))
    for a,m in itertools.product(range(2),METHODS):
        j = METHODS.index(m)
        conv, resources = [], []
        equal = {str(b): [] for b in (1,10,100)}
        for i,meta in enumerate(metas):
            records = meta["records"]
            cost = lambda r, field: float(np.asarray(r[field])[a,j].sum())
            eligible = [r for r in records if r["point"] >= 1000]
            hit = None
            for first, second in zip(eligible, eligible[1:]):
                if all(values(r["point"],a,m,"combination")[i] >= .85 for r in (first,second)):
                    hit = (first, second)
                    break
            r = hit[1] if hit else eligible[-1]
            conv.append(dict(seed=meta["seed"], first=hit[0]["point"] if hit else None,
                confirm=r["point"] if hit else None, labels=r["point"],
                cpu_s=cost(r,"method_cpu_s"), wall_s=cost(r,"method_wall_s"), censored=not bool(hit)))
            for b in (1,10,100):
                candidates = [r for r in records if cost(r,"method_cpu_s") <= b]
                r = candidates[-1] if candidates else None
                equal[str(b)].append(None if r is None else dict(seed=meta["seed"],point=r["point"],
                    cpu_s=cost(r,"method_cpu_s"),accuracy=values(r["point"],a,m,"combination")[i]))
            r = records[-1]
            resources.append(dict(seed=meta["seed"],point=r["point"],cpu_s=cost(r,"method_cpu_s"),
                wall_s=cost(r,"method_wall_s"),p95_predict_update_ns=r["p95_latency_ns"][a][j],
                state_bytes=r["serialized_state_bytes"][min(a,len(r["serialized_state_bytes"])-1)],
                updates=r["updates_per_arm_method"]))
        for section,val in (("convergence",conv),("equal_cpu",equal),("resources",resources)):
            check(section,f"{a}/{m}",val)
    if group == "dev":
        for p in PROBES:
            for kind in ("oracle","plugin","linear","z_ridge"):
                check("diagnostics",f"{p}/{kind}",agg([float(accuracy(d["probe_"+p+"_y"],d[kind+"_"+p])) for d in data]))
                if kind != "z_ridge":
                    check("diagnostics",f"{p}/{kind}/disagreement",agg([
                        float(np.mean(d[kind+"_"+p] != d["probe_"+p+"_y"])) for d in data]))
    return checks


if __name__ == "__main__":
    summary = json.loads((OUT/"summary.json").read_text(encoding="utf8"))
    for group in ("dev", "test"):
        print(group, audit(group, summary[group]), "sections checked")
