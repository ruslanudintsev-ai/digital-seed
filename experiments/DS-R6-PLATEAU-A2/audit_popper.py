"""Read-only independent A2 metric audit. Optional repeat writes only to a new temp dir."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
POINTS = (100, 300, 1000, 5000, 10000)
PRIMARY = (("full_B", "native"), ("full_b", "full_U"),
           ("full_B_tanh", "full_B"), ("full_ab", "full_b"))
SECONDARY = (("full_U", "full_B"), ("res_U", "res_B"), ("full_U", "full_P"),
             ("full_U", "full_H"), ("res_b", "res_U"), ("full_b", "res_b"),
             ("full_U", "res_U"), ("full_B_tanh", "full_B_linear"),
             ("full_avg", "full_b"), ("scaled_B", "res_B"), ("scaled_U", "res_U")) + tuple(
                 ("full_" + x + "_tanh", "full_" + y)
                 for x in ("B", "U", "b", "ab") for y in (x, x + "_linear"))


def check(ok, label):
    if not ok:
        raise AssertionError(label)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL)


def normalized(raw):
    return raw.replace(b"\r\n", b"\n")


def provenance():
    lock = read(HERE / "lock.json")
    registration = json.loads(git("show", "35aa6e7:" + (HERE / "lock.json").relative_to(ROOT).as_posix()))
    check(lock == registration, "lock registration")
    for path, expected in lock["sources"].items():
        check(digest(normalized(git("show", "35aa6e7:" + path))) == expected, "registered source")
        check(digest(normalized((ROOT / path).read_bytes())) == expected, "current source")
    gate = read(OUT / "gate.json")
    check(gate["decision"] == "PASS", "gate decision")
    check(gate["lock_sha256"] == digest((HERE / "lock.json").read_bytes()), "gate lock")
    rel = (OUT / "gate.json").relative_to(ROOT).as_posix()
    check(git("show", "e3c169d:" + rel) == (OUT / "gate.json").read_bytes(), "committed gate")
    check(not git("ls-tree", "-r", "--name-only", "e3c169d", "--",
                  (OUT / "test").relative_to(ROOT).as_posix()).strip(), "TEST absent at gate")
    for path, expected in gate["dev_artifacts"].items():
        raw = (OUT / path).read_bytes()
        check(digest(raw) == expected, "DEV gate artifact")
        blob = git("show", "e3c169d:" + (OUT / path).relative_to(ROOT).as_posix())
        check(normalized(blob) == normalized(raw), "DEV committed content at gate")
        if digest(blob) != expected:
            # The original Windows checkout used CRLF for this journal.
            check(path == "resources-dev.json" and digest(normalized(blob).replace(b"\n", b"\r\n")) == expected,
                  "gate byte reconstruction")
    manifest = read(OUT / "manifest.json")
    check(manifest["lock_sha256"] == gate["lock_sha256"], "manifest lock")
    for path, expected in manifest["sha256"].items():
        raw = (OUT / path).read_bytes()
        check(digest(raw) == expected, "manifest working bytes")
        check(digest(git("show", "HEAD:" + (OUT / path).relative_to(ROOT).as_posix())) == expected,
              "manifest Git bytes")
    return len(lock["sources"]), len(manifest["sha256"])


def ba(y, p):
    check(y.ndim == p.ndim == 1 and y.shape == p.shape, "shape")
    check(set(np.unique(y)) == {-1, 1} and set(np.unique(p)) <= {-1, 1}, "labels")
    return sum(int(np.count_nonzero((y == k) & (p == k))) /
               int(np.count_nonzero(y == k)) for k in (-1, 1)) / 2


def world_metrics(split, seed):
    folder = OUT / split / str(seed)
    meta = read(folder / "result.json")
    check(meta["status"] == "PASS" and meta["result"]["seed"] == seed, "world status")
    check(digest((folder / "predictions.npz").read_bytes()) == meta["npz_sha256"], "NPZ hash")
    result = meta["result"]
    metrics, online = {}, {}
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        expected_arrays = {"online/y", "online/native"}
        for group in ("combination", "primitive", "k1", "k2"):
            expected_arrays.update(("probe/" + group + "/keys", "probe/" + group + "/y"))
        snapshot_fields = ("B", "U", "P", "H", "c", "t", "sx", "sy", "xx", "xy",
                           "reservoir_x", "reservoir_y", "reservoir_indices", "weight", "bias")
        for point in POINTS:
            row = result["snapshots"][str(point)]
            check(row["full_n"] == point and row["reservoir_n"] == min(point, 512), "sample sizes")
            expected_groups = {"combination", "primitive", "k1"} | ({"k2"} if point >= 300 else set())
            check(set(row["metrics"]) == expected_groups, "groups")
            expected_arrays.update(f"{point}/{name}" for name in snapshot_fields)
            for group in expected_groups:
                y = z["probe/" + group + "/y"]
                check(len(y) == (512 if group in ("combination", "primitive") else 256), "probe count")
                check(len(row["metrics"][group]) == 25, "readout count")
                for method, recorded in row["metrics"][group].items():
                    expected_arrays.add(f"{point}/{group}/{method}")
                    v = ba(y, z[f"{point}/{group}/{method}"])
                    check(abs(v - recorded) < 1e-14, "raw BA")
                    metrics[point, group, method] = 100 * v
                for a, b in (("native", "res_B"), ("full_bbdup", "full_b"), ("full_rot", "full_ab")):
                    check(np.array_equal(z[f"{point}/{group}/{a}"], z[f"{point}/{group}/{b}"]),
                          "control prediction equality")
            check(row["errors"]["score"] <= 1e-8, "native score tolerance")
        check(set(z.files) == expected_arrays, "unaccounted archive arrays")
        y, p = z["online/y"], z["online/native"]
        check(len(y) == len(p) == 10000, "online length")
        for key, value in result["online_ba"].items():
            lo, hi = map(int, key.split("-"))
            v = ba(y[lo-1:hi], p[lo-1:hi])
            check(abs(v-value) < 1e-14, "online BA")
            online[key] = 100*v
    return metrics, online, result


def interval(values, indices, contrast=False):
    v = np.asarray(values, dtype=float)
    check(v.shape == (8,) and np.isfinite(v).all(), "bootstrap input")
    means = np.sort(v[indices].sum(axis=1) / 8)
    def quantile(q):
        pos = (len(means)-1)*q
        low = int(pos)
        return float(means[low] + (pos-low)*(means[min(low+1, len(means)-1)]-means[low]))
    lo, hi = quantile(.025), quantile(.975)
    out = {"mean": float(sum(v)/8), "ci95": [lo, hi], "worlds": v.tolist()}
    if contrast:
        out["decision"] = ("SUPPORTED" if out["mean"] >= 1 and lo > 0 else
                           "NO_SUPPORT_AT_1PP" if hi < 1 else "UNRESOLVED")
    return out


def compare(a, b):
    if isinstance(a, dict):
        check(isinstance(b, dict) and set(a) == set(b), "summary keys")
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        check(len(a) == len(b), "summary length")
        for x, y in zip(a, b):
            compare(x, y)
    elif isinstance(a, (float, int)):
        check(abs(a-b) <= 1e-10, "summary number")
    else:
        check(a == b, "summary value")


def main(repeat):
    started, cpu = time.perf_counter(), time.process_time()
    nsource, nartifact = provenance()
    cfg = read(HERE / "config.json")
    check(len(cfg["dev"]) == 3 and len(cfg["test"]) == 8 and
          not set(cfg["dev"]) & set(cfg["test"]), "world counts")
    for seed in cfg["dev"]:
        world_metrics("dev", seed)
    worlds = [world_metrics("test", seed) for seed in cfg["test"]]
    summary = read(OUT / "summary.json")
    ix = np.random.default_rng(96199).integers(0, 8, size=(10000, 8))
    def metric(p, g, m):
        return np.array([w[0][p, g, m] for w in worlds])
    absolute = {}
    for p, g, m in worlds[0][0]:
        absolute.setdefault(f"{p}/{g}", {})[m] = interval(metric(p, g, m), ix)
    compare(absolute, summary["absolute_ba_percent"])
    for section, pairs in (("primary_pp", PRIMARY), ("secondary_pp", SECONDARY)):
        contrasts = {}
        for group in ("combination", "primitive"):
            for a, b in pairs:
                contrasts[f"{group}/{a}-{b}"] = interval(
                    metric(10000, group, a)-metric(10000, group, b), ix, True)
        compare(contrasts, summary[section])
    early = {g: interval(metric(100, g, "native")-metric(100, g, "full_b"), ix, True)
             for g in ("combination", "primitive")}
    compare(early, summary["early_native_minus_raw_pp"])
    retention = {}
    for g, base in (("k1", 100), ("k2", 300)):
        for p in POINTS:
            if p >= base:
                delta = metric(p, g, "native")-metric(base, g, "native")
                entry = interval(delta, ix, True)
                entry["loss_over_5pp_worlds"] = [i for i, v in enumerate(delta) if v < -5]
                retention[f"{g}/{p}"] = entry
    compare(retention, summary["retention_pp"])
    compare({k: interval([w[1][k] for w in worlds], ix) for k in worlds[0][1]},
            summary["online_ba_percent"])
    storage = {str(p): {k: [w[2]["snapshots"][str(p)][k] for w in worlds]
                       for k in ("full_n", "reservoir_n", "state_pickle_bytes",
                                 "history_bytes_used", "history_bytes_allocated")} for p in POINTS}
    compare(storage, summary["storage_bytes"])
    interpretation = {}
    for group in ("combination", "primitive"):
        primary = summary["primary_pp"][group + "/full_B_tanh-full_B"]["decision"]
        control = summary["secondary_pp"][group + "/full_B_tanh-full_B_linear"]["decision"]
        interpretation[group] = ("SUPPORTED_IN_FIXED_CLASS" if primary == control == "SUPPORTED"
                                 else "UNRESOLVED")
    compare(interpretation, summary["nonlinear_interpretation"])
    check(summary["energy"] == "NOT_MEASURED", "energy label")
    print(f"PASS sources={nsource} manifest={nartifact} worlds=11 all BA/bootstrap/retention/storage")
    if repeat:
        # Fixed diagnostic code, one already-opened TEST world, no supervisor or result writes.
        import diagnostic
        seed = cfg["test"][0]
        with tempfile.TemporaryDirectory(prefix="a2-popper-") as tmp:
            target = Path(tmp) / "predictions.npz"
            def save(arrays):
                with target.open("xb") as f:
                    np.savez_compressed(f, **arrays)
            result = diagnostic.run_world(seed, True, save, lambda *_: None)
            original = OUT / "test" / str(seed)
            recorded = read(original / "result.json")["result"]
            for k in ("snapshots", "online_ba", "energy"):
                compare(result[k], recorded[k])
            with np.load(target, allow_pickle=False) as a, np.load(
                    original / "predictions.npz", allow_pickle=False) as b:
                check(set(a.files) == set(b.files), "repeat array keys")
                for key in a.files:
                    check(np.array_equal(a[key], b[key]), "repeat array")
                print(f"PASS isolated repeat seed={seed} exact_arrays={len(a.files)}")
    print(f"audit CPU_s={time.process_time()-cpu:.3f} wall_s={time.perf_counter()-started:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    main(args.repeat)
