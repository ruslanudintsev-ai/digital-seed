"""Resource accounting and a single-worker watchdog."""
import ctypes
import multiprocessing
from multiprocessing.connection import wait
import os
from pathlib import Path
import sys
import threading
import time

CPU_LIMIT = WALL_LIMIT = 7200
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
        handle = w.HANDLE(process.sentinel) if process else kernel.GetCurrentProcess()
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


def await_supervisor(channel, parent_pid):
    """Accept a private spawn pipe only from the live multiprocessing parent."""
    parent = multiprocessing.parent_process()
    if parent is None or parent.pid != parent_pid or os.getppid() != parent_pid or not parent.is_alive():
        raise ValueError("live supervisor parent required")

    def watch_parent():
        wait([parent.sentinel])
        os._exit(1)

    threading.Thread(target=watch_parent, daemon=True).start()
    try:
        channel.send(("ready", os.getpid()))
        if not channel.poll(10) or channel.recv() != "start" or not parent.is_alive():
            raise ValueError("supervisor handshake failed")
    finally:
        channel.close()


def supervise(target, arguments, limit=7200):
    """Watch the worker from outside; terminate on limits or monitoring failure."""
    peak_combined = 0
    last_worker_cpu = 0.0
    context = multiprocessing.get_context("spawn")
    parent_channel, child_channel = context.Pipe()
    process = context.Process(target=target, args=(*arguments, child_channel, os.getpid()))
    try:
        process.start()
        child_channel.close()
        started = False
        while process.is_alive():
            try:
                worker_cpu, peak = process_usage(process)
            except (OSError, FileNotFoundError):
                if not process.is_alive():
                    break
                raise
            last_worker_cpu = worker_cpu
            peak_combined = max(peak_combined, peak + process_usage()[1])
            if (time.monotonic() - START >= limit - 0.5
                    or worker_cpu + time.process_time() >= limit - 0.5
                    or peak_combined > RSS_LIMIT):
                raise BudgetExceeded("supervisor resource limit")
            if not started and parent_channel.poll():
                if parent_channel.recv() != ("ready", process.pid):
                    raise ValueError("unexpected worker handshake")
                parent_channel.send("start")
                started = True
            time.sleep(0.03)
        process.join()
        code = process.exitcode
        if not started:
            raise ValueError("worker exited before supervisor handshake")
        import json
        print(json.dumps({"supervisor_sample": {
            "wall_seconds": time.monotonic() - START,
            "last_observed_worker_cpu_seconds": last_worker_cpu,
            "supervisor_cpu_seconds": time.process_time(),
            "peak_combined_working_set_upper_sample_bytes": peak_combined}}),
            file=sys.stderr, flush=True)
        return code, max(time.monotonic() - START,
                         last_worker_cpu + time.process_time())
    finally:
        parent_channel.close()
        child_channel.close()
        if process.pid is not None:
            if process.is_alive():
                process.kill()
            process.join()
            process.close()
