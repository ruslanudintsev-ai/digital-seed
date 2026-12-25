"""Bounded sequential A2 supervisor. Existing phases and artifacts cannot be overwritten."""
import os
import time
START = time.perf_counter()
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import psutil
import register
from safety import sha, write_new

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
CFG = register.CFG


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def artifacts(folder):
    return {p.relative_to(OUT).as_posix(): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def validate_gate(require_commit):
    gate = OUT/"gate.json"
    if not gate.is_file() or (require_commit and not register.committed(gate)):
        raise RuntimeError("committed gate required")
    g = read(gate)
    if g["decision"] != "PASS" or g["lock_sha256"] != sha(HERE/"lock.json"):
        raise RuntimeError("gate not PASS or lock changed")
    expected = artifacts(OUT/"dev")
    for name in ("resources-dev.json", "report-calibration.json"):
        expected[name] = sha(OUT/name)
    if g["dev_artifacts"] != expected:
        raise RuntimeError("DEV artifacts changed")
    if require_commit and not all(register.committed(OUT/p) for p in expected):
        raise RuntimeError("DEV artifacts must be committed")
    return g


def authorize(split):
    marker = OUT/split/"phase.json"
    if not marker.is_file():
        raise RuntimeError("phase reservation required")
    m = read(marker)
    parent = psutil.Process().parent()
    if not parent or parent.pid != m["supervisor_pid"] or m["lock_sha256"] != sha(HERE/"lock.json"):
        raise RuntimeError("supervisor required")
    cmd = parent.cmdline()
    if len(cmd) < 2 or cmd[-1] != split or not any(Path(v).name == "run.py" for v in cmd[:-1]):
        raise RuntimeError("invalid supervisor")
    lock = read(HERE/"lock.json")
    if lock["sources"] != register.sources() or lock["versions"] != register.versions() or lock["config"] != CFG:
        raise RuntimeError("worker registration mismatch")
    if split == "test":
        validate_gate(False)


def worker(split, seed):
    if split not in ("dev", "test") or seed not in CFG[split]:
        raise RuntimeError("invalid world")
    authorize(split)
    folder = OUT/split/str(seed)
    folder.mkdir()  # Exclusive claim, including interrupted workers.
    import numpy as np
    from diagnostic import run_world

    def checkpoint(arrays, result):
        tmp = folder/"working.npz"
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        tmp.replace(folder/"partial.npz")
        # Checkpoint is owned by this worker; final artifacts are always exclusive.
        from safety import validate
        validate(result)
        tmpj = folder/"working.json"
        tmpj.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
        tmpj.replace(folder/"partial.json")

    try:
        def save(arrays):
            with (folder/"predictions.npz").open("xb") as f:
                np.savez_compressed(f, **arrays)
        result = run_world(seed, split == "test", save, checkpoint)
        write_new(folder/"result.json", {"status": "PASS", "result": result,
                                        "npz_sha256": sha(folder/"predictions.npz")})
        for name in ("partial.npz", "partial.json"):
            (folder/name).unlink(missing_ok=True)
    except BaseException as exc:
        write_new(folder/"error.json", {"status": "UNRESOLVED", "error_type": type(exc).__name__})
        raise


def report_worker(split):
    authorize(split)
    write_new(OUT/split/"report-claim.json", {"phase": split})
    import report
    report.main(["--calibrate"] if split == "dev" else [])


def child_usage(child):
    if os.name == "nt":
        from ctypes import wintypes
        times = [wintypes.FILETIME() for _ in range(4)]
        fn = ctypes.windll.kernel32.GetProcessTimes
        fn.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)]*4
        fn.restype = wintypes.BOOL
        if not fn(int(child._handle), *[ctypes.byref(x) for x in times]):
            raise RuntimeError("process timing unavailable")
        return sum((x.dwHighDateTime << 32)+x.dwLowDateTime for x in times[2:])/1e7
    import resource
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime+r.ru_stime


def launch(args, prior_cpu, prior_wall, child_total, previous_usage):
    start, cpu0 = time.perf_counter(), time.process_time()
    child = subprocess.Popen([sys.executable, "-B", str(HERE/"run.py"), *args], cwd=HERE,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    parent = psutil.Process()
    peak = worker_peak = 0
    stopped = None
    while child.poll() is None:
        try:
            proc = psutil.Process(child.pid)
            mem = proc.memory_info()
            rss = max(mem.rss, getattr(mem, "peak_wset", 0))
            worker_peak = max(worker_peak, rss)
            peak = max(peak, rss+parent.memory_info().rss)
            ct = proc.cpu_times()
            cpu = prior_cpu + time.process_time() + child_total + ct.user + ct.system
            wall = prior_wall + time.perf_counter()-START
            if cpu >= CFG["cpu_seconds"] or wall >= CFG["wall_seconds"] or peak >= CFG["rss_bytes"]:
                stopped = "RESOURCE_LIMIT"
                child.kill()
                break
        except psutil.NoSuchProcess:
            pass
        time.sleep(.025)
    code = child.wait()
    usage = child_usage(child)
    child_cpu = usage if os.name == "nt" else usage-previous_usage
    return {"args": args, "exit": code, "child_cpu_s": child_cpu,
            "parent_cpu_s": time.process_time()-cpu0, "wall_s": time.perf_counter()-start,
            "worker_peak_rss_bytes": worker_peak, "peak_combined_rss_bytes": peak,
            "stop_reason": stopped}, usage


def phase(split):
    register.verify()
    prior_cpu = prior_wall = 0.
    if split == "dev":
        OUT.mkdir()  # Exclusive reservation for the whole pilot.
    else:
        g = validate_gate(True)
        prior_cpu, prior_wall = g["spent_cpu_s"], g["spent_wall_s"]
    (OUT/split).mkdir()
    write_new(OUT/split/"phase.json", {"supervisor_pid": os.getpid(),
              "lock_sha256": sha(HERE/"lock.json"), "phase": split})
    rows, child_total, usage = [], 0., 0.
    commands = [["_world", split, str(s)] for s in CFG[split]] + [["_report", split]]
    for cmd in commands:
        row, usage = launch(cmd, prior_cpu, prior_wall, child_total, usage)
        rows.append(row)
        child_total += row["child_cpu_s"]
        cpu = prior_cpu + time.process_time() + child_total
        wall = prior_wall + time.perf_counter()-START
        peak = max(r["peak_combined_rss_bytes"] for r in rows)
        ok = row["exit"] == 0 and not row["stop_reason"] and cpu < CFG["cpu_seconds"] and wall < CFG["wall_seconds"] and peak < CFG["rss_bytes"]
        res = {"status": "PASS" if ok else "UNRESOLVED", "phase": split, "runs": rows,
               "total_cpu_s": cpu-prior_cpu, "total_wall_s": wall-prior_wall,
               "cumulative": {"cpu_s": cpu, "wall_s": wall, "peak_combined_rss_bytes": peak},
               "energy": "NOT_MEASURED", "lock_sha256": sha(HERE/"lock.json")}
        # This file is a phase-owned journal. It is never reused by another invocation.
        journal = OUT/("resources-"+split+".json")
        if len(rows) == 1:
            write_new(journal, res)
        else:
            from safety import validate
            validate(res)
            temp = OUT/("resources-"+split+".working")
            with temp.open("x", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.write("\n")
            temp.replace(journal)
        print(split, len(rows), res["status"], "CPU", round(cpu, 3), "wall", round(wall, 3), flush=True)
        if not ok:
            write_new(OUT/"censoring.json", {"phase": split, "command": cmd, "reason": row,
                                           "decision": "UNRESOLVED", "cpu_s": cpu, "wall_s": wall})
            raise RuntimeError("phase censored")
    if split == "test":
        report = OUT/"REPORT.ru.md"
        with report.open("a", encoding="utf-8") as f:
            f.write(f"\n## Измеренная стоимость\n\nCPU {cpu:.3f} с, wall {wall:.3f} с. "
                    f"Пиковый суммарный RSS TEST {peak} байт. Энергия NOT_MEASURED.\n")
        files = {p.relative_to(OUT).as_posix(): sha(p) for p in sorted(OUT.rglob("*")) if p.is_file()}
        write_new(OUT/"manifest.json", {"sha256": files, "lock_sha256": sha(HERE/"lock.json")})


def gate():
    register.verify()
    if (OUT/"gate.json").exists() or (OUT/"test").exists():
        raise RuntimeError("gate already exists or TEST opened")
    dev = read(OUT/"resources-dev.json")
    if dev["status"] != "PASS" or len(dev["runs"]) != 4:
        raise RuntimeError("three DEV worlds and report required")
    for seed in CFG["dev"]:
        folder = OUT/"dev"/str(seed)
        meta = read(folder/"result.json")
        if meta["status"] != "PASS" or meta["npz_sha256"] != sha(folder/"predictions.npz"):
            raise RuntimeError("invalid DEV artifact")
    cal = read(OUT/"report-calibration.json")
    if cal["archive_reads"] != 8:
        raise RuntimeError("eight archive calibration required")
    worlds, fixed = dev["runs"][:3], dev["runs"][3]
    factor = CFG["forecast_factor"]
    ac, aw = cal["audit_cpu_wall_s"]
    gc, gw = cal["aggregate_output_cpu_wall_s"]
    spent_cpu = dev["total_cpu_s"] + time.process_time()
    spent_wall = dev["total_wall_s"] + time.perf_counter()-START
    # The calibrated report already reads eight archives. Include startup and supervisor overhead.
    overhead_cpu = max(0., fixed["child_cpu_s"]+fixed["parent_cpu_s"]-ac-gc)
    overhead_wall = max(0., fixed["wall_s"]-aw-gw)
    cpu = spent_cpu + factor*(8*max(r["child_cpu_s"]+r["parent_cpu_s"] for r in worlds)+ac+gc+overhead_cpu)
    wall = spent_wall + factor*(8*max(r["wall_s"] for r in worlds)+aw+gw+overhead_wall)
    rss = factor*max(r["peak_combined_rss_bytes"] for r in dev["runs"])
    ok = cpu <= CFG["cpu_seconds"] and wall <= CFG["wall_seconds"] and rss <= CFG["rss_bytes"]
    files = artifacts(OUT/"dev")
    for name in ("resources-dev.json", "report-calibration.json"):
        files[name] = sha(OUT/name)
    decision = {"decision": "PASS" if ok else "UNRESOLVED",
                "forecast": {"cpu_s": cpu, "wall_s": wall, "rss_bytes": rss},
                "report_calibration": cal, "spent_cpu_s": spent_cpu, "spent_wall_s": spent_wall,
                "dev_artifacts": files, "lock_sha256": sha(HERE/"lock.json"), "energy": "NOT_MEASURED"}
    write_new(OUT/"gate.json", decision)
    print("gate", decision["decision"], json.dumps(decision["forecast"]))
    if not ok:
        raise RuntimeError("forecast exceeds limits")


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "_world" and len(sys.argv) == 4:
        worker(sys.argv[2], int(sys.argv[3]))
    elif action == "_report" and len(sys.argv) == 3 and sys.argv[2] in ("dev", "test"):
        report_worker(sys.argv[2])
    elif action in ("dev", "test") and len(sys.argv) == 2:
        phase(action)
    elif action == "gate" and len(sys.argv) == 2:
        gate()
    else:
        raise RuntimeError("use dev, gate or test")


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print("A2 stopped:", type(exc).__name__, file=sys.stderr)
        sys.exit(1)
