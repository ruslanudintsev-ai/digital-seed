"""Explicitly gated, supervised CPU-only execution. Outputs must be outside Git."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiment import REGIMES, run_world, summarize
from guards import ROOT, authorize, digest, make_gate, read, registration, verify_evidence, write


def process_usage(pid):
    """CPU seconds and peak working set. Returns None after a process exits."""
    if os.name == "nt":
        from ctypes import wintypes as w
        class Memory(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                 "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                 "PagefileUsage", "PeakPagefileUsage")]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        kernel.OpenProcess.restype = w.HANDLE
        kernel.CloseHandle.argtypes = [w.HANDLE]
        kernel.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
        psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(Memory), w.DWORD]
        handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
        if not handle:
            return None
        try:
            times = [w.FILETIME() for _ in range(4)]
            mem = Memory()
            mem.cb = ctypes.sizeof(mem)
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                return None
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(mem), mem.cb):
                return None
            ticks = sum((t.dwHighDateTime << 32) + t.dwLowDateTime for t in times[2:])
            return ticks / 10_000_000, mem.PeakWorkingSetSize
        finally:
            kernel.CloseHandle(handle)
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        status = Path(f"/proc/{pid}/status").read_text().splitlines()
        peak = next(int(s.split()[1]) * 1024 for s in status if s.startswith("VmHWM:"))
        return (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK"), peak
    except (OSError, IndexError, StopIteration):
        return None


def worker(args, c):
    authorize(args.scope, args.receipt, args.gate, args.dev)
    out = Path(args.out).resolve()
    if out == ROOT.parents[1] or ROOT.parents[1] in out.parents:
        raise ValueError("run output must be outside the repository")
    used = read(args.dev)["resources"] if args.scope == "TEST" else {"cpu_s": 0, "wall_s": 0}
    start = time.perf_counter()
    checks = 0
    def check():
        nonlocal checks
        checks += 1
        if (time.process_time() + used["cpu_s"] > c["cpu_seconds"]
                or time.perf_counter() - start + used["wall_s"] > c["wall_seconds"]):
            raise RuntimeError("worker time ceiling exceeded")
        if checks % 64 == 0:
            usage = process_usage(os.getpid())
            if not usage or usage[1] > c["rss_bytes"]:
                raise RuntimeError("worker RSS unavailable or exceeded")
    rows = []
    with (Path(args.out) / "rows.jsonl").open("x", encoding="utf-8") as f:
        for seed in c[args.scope.lower() + "_seeds"]:
            for regime in REGIMES:
                check()
                row = {"seed": seed, "regime": regime,
                       "methods": run_world(seed, regime, c, check, scope=args.scope,
                                            receipt_path=args.receipt, gate_path=args.gate, dev_path=args.dev)}
                rows.append(row)
                f.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
                f.flush()
    write(Path(args.out) / "summary.json", summarize(rows, c))
    usage = process_usage(os.getpid())
    if not usage or usage[1] > c["rss_bytes"]:
        raise RuntimeError("worker RSS unavailable or exceeded")
    write(Path(args.out) / "worker.json", {"cpu_s": time.process_time(), "rss_bytes": usage[1],
          "wall_s": time.perf_counter() - start, "life_count": len(rows),
          "state_bytes": max(m["state_bytes"] for r in rows for m in r["methods"].values())})


def supervise(args, c):
    reg, receipt, gate = authorize(args.scope, args.receipt, args.gate, args.dev)
    out = Path(args.out).resolve()
    repo = ROOT.parents[1]
    if out == repo or repo in out.parents:
        raise ValueError("run output must be outside the repository")
    out.mkdir(parents=True, exist_ok=False)
    remaining_cpu, remaining_wall = c["cpu_seconds"], c["wall_seconds"]
    if args.scope == "TEST":
        used = read(args.dev)["resources"]
        remaining_cpu -= used["cpu_s"]
        remaining_wall -= used["wall_s"]
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env["PYTHONHASHSEED"] = "0"
    cmd = [sys.executable, str(ROOT / "run.py"), "run", "--worker", "--scope", args.scope,
           "--receipt", str(Path(args.receipt).resolve()), "--out", str(out)]
    for flag, value in (("--gate", args.gate), ("--dev", args.dev)):
        if value:
            cmd.extend([flag, str(Path(value).resolve())])
    start, cpu_start = time.perf_counter(), time.process_time()
    peak, child_cpu, failure = 0, 0.0, None
    with (out / "stderr.log").open("xb") as err:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=err)
        while True:
            child = process_usage(p.pid)
            parent = process_usage(os.getpid())
            if child:
                child_cpu = max(child_cpu, child[0])
                peak = max(peak, child[1] + (parent[1] if parent else 0))
            elapsed = time.perf_counter() - start
            cpu = child_cpu + time.process_time() - cpu_start
            if elapsed > remaining_wall or cpu > remaining_cpu or peak > c["rss_bytes"]:
                failure = "hard resource ceiling exceeded"
                p.kill()
                p.wait()
                break
            if p.poll() is not None:
                break
            time.sleep(0.02)
    if p.returncode or failure:
        write(out / "failure.json", {"status": "FAIL", "reason": failure or "worker failed",
              "returncode": p.returncode, "cpu_s": child_cpu, "wall_s": time.perf_counter() - start,
              "rss_bytes": peak, "registration_sha256": reg})
        raise RuntimeError("run stopped; partial evidence retained in " + str(out))
    meta = read(out / "worker.json")
    parent = process_usage(os.getpid())
    if not parent:
        raise RuntimeError("supervisor RSS unavailable")
    peak = max(peak, meta["rss_bytes"] + parent[1])
    resources = {"cpu_s": meta["cpu_s"] + time.process_time() - cpu_start,
                 "wall_s": time.perf_counter() - start, "rss_bytes": peak,
                 "state_bytes": meta["state_bytes"]}
    if (resources["cpu_s"] > remaining_cpu or resources["wall_s"] > remaining_wall
            or peak > c["rss_bytes"] or meta["state_bytes"] > c["state_bytes"]):
        write(out / "failure.json", {"status": "FAIL", "reason": "final resource ceiling", "resources": resources})
        raise RuntimeError("final resource ceiling exceeded")
    result = {"status": "COMPLETE", "scope": args.scope, "registration_sha256": reg,
              "receipt": receipt, "gate": gate, "life_count": meta["life_count"],
              "resources": resources, "python": sys.version, "platform": sys.platform,
              "rows_sha256": digest((out / "rows.jsonl").read_bytes()),
              "summary_sha256": digest((out / "summary.json").read_bytes()),
              "energy": "NOT_MEASURED"}
    write(out / "result.json", result)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--scope", choices=("DEV", "TEST"), required=True)
    run.add_argument("--receipt", required=True)
    run.add_argument("--gate")
    run.add_argument("--dev")
    run.add_argument("--out", required=True)
    run.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    gate = sub.add_parser("gate")
    gate.add_argument("--dev", required=True)
    gate.add_argument("--out", required=True)
    args = parser.parse_args()
    c = read(ROOT / "config.json")
    if args.action == "gate":
        out = Path(args.out).resolve()
        if out == ROOT.parents[1] or ROOT.parents[1] in out.parents:
            raise ValueError("gate output must be outside the repository")
        reg = registration()
        data = Path(args.dev).read_bytes()
        dev = verify_evidence(args.dev)
        g = make_gate(dev, digest(data), c, reg)
        with out.open("xb") as f:
            from guards import canonical
            f.write(canonical(g) + b"\n")
        print("PASS" if g["pass"] else "FAIL")
    elif args.worker:
        worker(args, c)
    else:
        supervise(args, c)


if __name__ == "__main__":
    main()
