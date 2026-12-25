"""Seal, execute sequential isolated workers, and analyze the registered pilot."""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import copy
import ctypes
import gzip
import hashlib
import json
import pickle
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from model import D, METHODS, PHASES, STREAMS, Life, Stream, digest, sign

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV = tuple(range(126900, 126904))
TEST = tuple(range(127000, 127016))
SOURCE = ("model.py", "run.py", "analyze.py", "test_pilot.py", "PREREG.ru.md")
LOCK = HERE / "manifest.json"
END = 512 + 6 * 1024
POINTS = (32, 64, 128, 256, 512, 1024)
MIB = 1024**2


def normalized(data):
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    return data.replace(b"\r\n", b"\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def environment():
    cfg = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return {"python": platform.python_version(), "numpy": np.__version__,
            "os": platform.platform(), "machine": platform.machine(),
            "blas": cfg["name"], "blas_version": cfg["version"], "blas_threads": 1}


def source_hashes():
    return {name: sha(normalized((HERE / name).read_bytes())) for name in SOURCE}


def specification():
    return {"version": 1, "dev": DEV, "test": TEST, "streams": STREAMS,
            "methods": METHODS, "phases": PHASES, "dimension": D,
            "passive": 512, "phase_pairs": 1024, "window": 256, "refresh": 16,
            "reservoir": 512, "ridge": 1, "regularization": .1,
            "stress": "C coordinate 0 rho=0.95 only", "points": POINTS,
            "cpu_per_method_s": 300, "rss_bytes": 512*MIB, "total_cpu_s": 1800,
            "bootstrap_seed": 91377, "bootstrap_samples": 10000}


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def seal():
    if LOCK.exists():
        raise RuntimeError("manifest already exists")
    LOCK.write_bytes(json_bytes({"config": specification(), "environment": environment(),
                                 "sources": source_hashes(),
                                 "command": "python run.py dev; if PASS: python run.py test"}))


def verify_lock():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if lock["sources"] != source_hashes() or lock["environment"] != environment():
        raise RuntimeError("source or environment differs from preregistration")
    if json_bytes(lock["config"]) != json_bytes(specification()):
        raise RuntimeError("configuration differs from preregistration")
    for name in (*SOURCE, "manifest.json"):
        rel = (HERE / name).relative_to(ROOT).as_posix()
        blob = subprocess.check_output(["git", "show", "HEAD:" + rel], cwd=ROOT)
        if normalized(blob) != normalized((HERE / name).read_bytes()):
            raise RuntimeError("uncommitted source: " + name)
    return sha(LOCK.read_bytes())


def peak_rss():
    if os.name == "nt":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        fn = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), wintypes.DWORD]
        if not fn(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return c.PeakWorkingSetSize
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v if sys.platform == "darwin" else v * 1024


def save_checkpoint(path, life, lock_hash):
    payload = pickle.dumps(life, protocol=5)
    envelope = {"version": 1, "lock": lock_hash, "sha256": sha(payload), "payload": payload}
    pending = path.with_suffix(".pending")
    with pending.open("wb") as f:
        pickle.dump(envelope, f, protocol=5)
        f.flush()
        os.fsync(f.fileno())
    os.replace(pending, path)


def load_checkpoint(path, lock_hash):
    # Only locally created synthetic files are accepted by this private entry point.
    with path.open("rb") as f:
        env = pickle.load(f)
    if (set(env) != {"version", "lock", "sha256", "payload"} or env["version"] != 1
            or env["lock"] != lock_hash or sha(env["payload"]) != env["sha256"]):
        raise ValueError("invalid checkpoint envelope")
    life = pickle.loads(env["payload"])
    required = {"uuid", "stream", "models", "pos", "seed", "equal_rng", "equal", "fresh", "diagnostics"}
    if not isinstance(life, Life) or set(vars(life)) != required or not life.uuid:
        raise ValueError("incomplete life")
    if not 0 <= life.pos <= END or not life.models:
        raise ValueError("invalid position")
    for m in life.models.values():
        if m.pairs != life.pos or m.labels != max(0, life.pos - 512):
            raise ValueError("inconsistent counters")
    return life


def trace_step(life):
    _, pred, _, _, _, _ = life.step()
    return [pred, digest(life)]


def resume(path, lock_hash):
    life = load_checkpoint(path, lock_hash)
    trace = [trace_step(life) for _ in range(64)]
    return {"trace": trace, "cpu": time.process_time(), "rss": peak_rss()}


def execute(args, timeout):
    """Measure actual child CPU, including interpreter startup and output."""
    if os.name != "nt":
        import resource
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
    p = subprocess.Popen([sys.executable, str(HERE / "run.py"), *args],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         encoding="utf-8")
    try:
        stdout, stderr = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        raise RuntimeError("worker wall timeout")
    if os.name == "nt":
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = kernel.GetProcessTimes
        fn.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        times = [wintypes.FILETIME() for _ in range(4)]
        if not fn(int(p._handle), *(ctypes.byref(t) for t in times)):
            raise OSError("GetProcessTimes failed")
        cpu = sum((t.dwHighDateTime << 32 | t.dwLowDateTime) / 1e7 for t in times[2:])
    else:
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    if p.returncode:
        raise RuntimeError("worker failed: " + stderr[-2000:])
    return json.loads(stdout), cpu


class Meter:
    def __init__(self):
        self.cpu = {"main": 0., "diag": 0.}
        self.latency_ns = 0

    def __call__(self, kind, method, fn, *args):
        c, w = time.process_time_ns(), time.perf_counter_ns()
        result = fn(*args)
        self.cpu[kind] += (time.process_time_ns() - c) / 1e9
        if kind == "main":
            self.latency_ns += time.perf_counter_ns() - w
        return result


def symbol(y):
    return "+" if y == 1 else "-"


def frozen_probes(life, probes, families):
    model = copy.deepcopy(next(iter(life.models.values())))
    return {str(f): "".join(symbol(model.predict(x)) for x, _ in probes[f])
            for f in families}


def make_probes(seed, mapping):
    result = []
    for f in range(2):
        stream = Stream(seed, probe=f, mapping=mapping)
        result.append([stream.frame(f) for _ in range(256)])
    return result


def worker(seed, method, stress, stage, budget, lock_hash):
    start = time.perf_counter()
    diagnostics = stage == "test" and method in METHODS[:2]
    life = Life(seed, stress, diagnostics, (method,))
    meter = Meter()
    probes = make_probes(seed, life.stream.q) if stage == "test" else None
    out = {"seed": seed, "method": method, "stress": stress, "stage": stage,
           "phases": [{"y": "", "pred": "", "oracle": "", "fresh": "", "equal": ""}
                      for _ in PHASES], "probes": {}, "checkpoint": None}
    latency, child_cpu, child_rss = [], 0., 0
    stream_hash = hashlib.sha256()
    check_trace = []
    checkpoint_check = stage == "dev" and seed == DEV[0] and method == "candidate" and not stress
    temp = None
    try:
        for i in range(END):
            if i % 64 == 0:
                if time.process_time() + child_cpu >= budget - 1 or peak_rss() >= 512*MIB:
                    raise RuntimeError("CPU or RSS budget reached")
            meter.latency_ns = 0
            phase, predictions, y, branch, a, b = life.step(meter)
            stream_hash.update(a.tobytes())
            stream_hash.update(b.tobytes())
            if y is not None:
                stream_hash.update(bytes([y + 1]))
            if phase >= 0:
                row = out["phases"][phase]
                row["y"] += symbol(y)
                row["pred"] += symbol(predictions[method])
                if stage == "dev" and method == "raw":
                    # Evaluation only. The privileged direction never enters a learner.
                    row["oracle"] += symbol(sign(life.stream.q[:, 0] @ b))
                if branch:
                    fresh, equal = branch[method]
                    row["fresh"] += symbol(fresh)
                    row["equal"] += symbol(equal)
                latency.append(meter.latency_ns)
            if checkpoint_check and life.pos == 2560:
                temp = tempfile.TemporaryDirectory(prefix="ds-synthetic-")
                path = Path(temp.name).resolve() / "life.ckpt"
                if path.is_relative_to(ROOT):
                    raise RuntimeError("checkpoint must be outside repository")
                save_checkpoint(path, life, lock_hash)
                resumed, child_cpu = execute(["_resume", str(path), lock_hash],
                                             max(1, budget - time.process_time()))
                child_rss = resumed["rss"]
                expected = resumed["trace"]
                checkpoint_start = digest(life)
            if checkpoint_check and 2560 < life.pos <= 2624:
                check_trace.append([predictions, digest(life)])
                if life.pos == 2624:
                    ok = check_trace == expected
                    out["checkpoint"] = {"pass": ok, "start_state": checkpoint_start,
                                         "continuous_trace": sha(json_bytes(check_trace)),
                                         "restored_trace": sha(json_bytes(expected)),
                                         "steps": 64, "child_cpu": child_cpu,
                                         "child_peak_rss": child_rss}
                    if not ok:
                        raise RuntimeError("checkpoint continuation mismatch")
            if probes is not None and life.pos in (1536, 2560, 4608, 5632, END):
                families = (0,) if life.pos == 1536 else (0, 1)
                out["probes"][str(life.pos)] = frozen_probes(life, probes, families)
        if probes is not None:
            out["probe_y"] = ["".join(symbol(y) for _, y in group) for group in probes]
        out["complete"] = True
    except Exception as exc:
        out["complete"] = False
        out["error"] = type(exc).__name__ + ": " + str(exc)
    finally:
        if temp is not None:
            temp.cleanup()
    out["position"] = life.pos
    out["stream_sha256"] = stream_hash.hexdigest()
    out["state_bytes"] = len(pickle.dumps(next(iter(life.models.values())), protocol=5))
    out["array_window_bytes"] = 256*2*32*8 if method in ("candidate", "white") else 0
    out["array_reservoir_bytes"] = 512*32*8
    out["resources"] = {"process_cpu": time.process_time(), "child_cpu": child_cpu,
                        "peak_rss": max(peak_rss(), child_rss),
                        "main_cpu": meter.cpu["main"], "diagnostic_cpu": meter.cpu["diag"],
                        "wall": time.perf_counter() - start,
                        "p95_main_predict_update_us": float(np.percentile(latency, 95)/1000)
                        if latency else None}
    return out


def write_json(path, obj):
    path.write_bytes(json_bytes(obj))


def run_stage(stage):
    from analyze import dev_gate, read_records, test_summary, decision
    lock_hash = verify_lock()
    ledger_path = HERE / "ledger.json"
    status_path = HERE / "status.json"
    result_path = HERE / (stage + ".jsonl.gz")
    if result_path.exists():
        raise RuntimeError("results already exist; refusing to overwrite")
    if stage == "dev":
        if ledger_path.exists() or status_path.exists():
            raise RuntimeError("previous run exists")
        ledger = {"methods": {m: {"cpu": 0., "peak_rss": 0} for m in METHODS},
                  "workers": [], "parent_cpu": 0., "total_cpu": 0.,
                  "energy": "NOT_MEASURED", "lock_sha256": lock_hash}
    else:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if (status.get("dev_gate") != "PASS" or ledger["lock_sha256"] != lock_hash
                or status["dev_sha256"] != sha((HERE / "dev.jsonl.gz").read_bytes())
                or status["ledger_sha256"] != sha(ledger_path.read_bytes())):
            raise RuntimeError("heldout requires intact passing dev")
    previous_parent = ledger["parent_cpu"]
    worker_cpu = sum(x["cpu"] for x in ledger["workers"])
    complete = True
    jobs = ([(s, m, stress) for stress, methods in
             ((False, METHODS), (True, ("candidate", "full", "raw")))
             for s in DEV for m in methods] if stage == "dev" else
            [(s, m, False) for s in TEST for m in METHODS])
    with gzip.open(result_path, "xt", encoding="utf-8") as output:
        for seed, method, stress in jobs:
            parent_cpu = previous_parent + time.process_time()
            remaining = min(300 - ledger["methods"][method]["cpu"],
                            1800 - worker_cpu - parent_cpu)
            if remaining < 2:
                complete = False
                break
            args = ["_worker", str(seed), method, str(int(stress)), stage,
                    str(remaining), lock_hash]
            try:
                record, cpu = execute(args, max(5, remaining * 3))
            except Exception as exc:
                complete = False
                ledger["failure"] = str(exc)
                break
            cpu += record["resources"]["child_cpu"]
            worker_cpu += cpu
            ledger["workers"].append({"stage": stage, "seed": seed, "method": method,
                                      "stress": stress, "cpu": cpu,
                                      "peak_rss": record["resources"]["peak_rss"]})
            m = ledger["methods"][method]
            m["cpu"] += cpu
            m["peak_rss"] = max(m["peak_rss"], record["resources"]["peak_rss"])
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
            output.flush()
            if (not record["complete"] or m["cpu"] > 300 or m["peak_rss"] > 512*MIB
                    or worker_cpu + parent_cpu > 1800):
                complete = False
                break
    ledger["parent_cpu"] = previous_parent + time.process_time()
    ledger["total_cpu"] = worker_cpu + ledger["parent_cpu"]
    status = {"stage": stage, "complete": complete, "lock_sha256": lock_hash}
    if stage == "dev":
        status["dev_sha256"] = sha(result_path.read_bytes())
        if complete:
            records = read_records(result_path)
            gate = dev_gate(records, DEV)
            write_json(HERE / "dev-summary.json", gate)
            status["dev_gate"] = "PASS" if gate["pass"] else "FAIL"
            status["checkpoint"] = any(r["checkpoint"] and r["checkpoint"]["pass"] for r in records)
            status["decision"] = "READY_FOR_TEST" if gate["pass"] and status["checkpoint"] else "REVISE"
        else:
            status.update(dev_gate="NOT_RUN", decision="REVISE")
    else:
        status["test_sha256"] = sha(result_path.read_bytes())
        if complete:
            summary = test_summary(read_records(result_path), TEST)
            write_json(HERE / "test-summary.json", summary)
            checkpoint = json.loads(status_path.read_text(encoding="utf-8"))["checkpoint"]
            status.update(decision(summary, ledger, checkpoint))
        else:
            status["decision"] = "REVISE"
        status["dev_gate"] = "PASS"
        status["dev_sha256"] = sha((HERE / "dev.jsonl.gz").read_bytes())
    ledger["parent_cpu"] = previous_parent + time.process_time()
    ledger["total_cpu"] = worker_cpu + ledger["parent_cpu"]
    write_json(ledger_path, ledger)
    status["ledger_sha256"] = sha(ledger_path.read_bytes())
    write_json(status_path, status)
    print(json.dumps(status))


def main():
    args = sys.argv[1:]
    if args == ["seal"]:
        seal()
    elif args in (["dev"], ["test"]):
        run_stage(args[0])
    elif len(args) == 7 and args[0] == "_worker":
        _, seed, method, stress, stage, budget, lock_hash = args
        print(json.dumps(worker(int(seed), method, bool(int(stress)), stage, float(budget), lock_hash)))
    elif len(args) == 3 and args[0] == "_resume":
        print(json.dumps(resume(Path(args[1]), args[2])))
    else:
        raise SystemExit("usage: python run.py seal|dev|test")


if __name__ == "__main__":
    main()
