"""Resource accounting and a single-worker watchdog."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import time

CPU_LIMIT = WALL_LIMIT = 150
RSS_LIMIT = 512 * 1024**2
START = time.monotonic()


class BudgetExceeded(Exception):
    pass


def process_usage(process=None):
    """CPU seconds and peak working set of the worker (or this process)."""
    if os.name == "nt":
        from ctypes import wintypes as w

        class Counters(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("peak_working", "working", "peak_paged",
                "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = w.HANDLE
        handle = w.HANDLE(int(process._handle)) if process else kernel.GetCurrentProcess()
        kernel.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
        times = [w.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise OSError("GetProcessTimes failed")
        def seconds(t):
            return ((t.dwHighDateTime << 32) | t.dwLowDateTime) / 10**7
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(Counters), w.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return seconds(times[2]) + seconds(times[3]), counters.peak_working
    if sys.platform.startswith("linux"):
        pid = process.pid if process else os.getpid()
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        status = Path(f"/proc/{pid}/status").read_text().splitlines()
        peak = next(int(s.split()[1]) * 1024 for s in status if s.startswith("VmHWM:"))
        return (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK"), peak
    raise OSError("resource watchdog supports Windows and Linux only")


class Budget:
    def __init__(self):
        self.calls = 0

    def check(self):
        self.calls += 1
        if time.process_time() >= CPU_LIMIT or time.monotonic() - START >= WALL_LIMIT:
            raise BudgetExceeded("CPU or wall limit")
        if self.calls % 64 == 0 and process_usage()[1] > RSS_LIMIT:
            raise BudgetExceeded("RSS limit")

    def metrics(self):
        return {"cpu_seconds": time.process_time(), "wall_seconds": time.monotonic() - START,
                "peak_rss_bytes": process_usage()[1], "energy": "NOT_MEASURED"}


def supervise(arguments):
    """Watch the worker from outside; terminate on limits or monitoring failure."""
    peak_combined = 0
    last_worker_cpu = 0.0
    command = [sys.executable, "-B", "-m", "experiments.minigrid_eligibility_v1.runner",
               "_worker", *arguments]
    process = subprocess.Popen(command)
    try:
        while process.poll() is None:
            try:
                worker_cpu, peak = process_usage(process)
            except (OSError, FileNotFoundError):
                if process.poll() is not None:
                    break
                raise
            last_worker_cpu = worker_cpu
            peak_combined = max(peak_combined, peak + process_usage()[1])
            if (time.monotonic() - START >= WALL_LIMIT - 0.5
                    or worker_cpu + time.process_time() >= CPU_LIMIT - 0.5
                    or peak_combined > RSS_LIMIT):
                raise BudgetExceeded("supervisor resource limit")
            time.sleep(0.03)
        code = process.wait()
        import json
        print(json.dumps({"supervisor_sample": {
            "wall_seconds": time.monotonic() - START,
            "last_observed_worker_cpu_seconds": last_worker_cpu,
            "supervisor_cpu_seconds": time.process_time(),
            "peak_combined_working_set_upper_sample_bytes": peak_combined}}),
            file=sys.stderr, flush=True)
        return code
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
