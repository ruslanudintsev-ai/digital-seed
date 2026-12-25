"""Spawn one bounded worker and retain the final resource sample on every exit."""
import multiprocessing
import os
import time

from experiments.crafter_e020.runtime import (
    process_usage,
)


# Sum of sampled process peak working sets, including the supervisor.
RSS_LIMIT = 5 * 1024**3


class Stop(RuntimeError):
    pass


def monitor(target, args, seconds):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=target, args=(*args, child, os.getpid()))
    start, cpu = time.monotonic(), time.process_time()
    sample = {"peak_combined_bytes": 0, "worker_cpu_seconds": 0.0}
    result = {"reason": "monitor_error", "sample": sample, "exitcode": None}
    try:
        proc.start()
        child.close()
        started = False
        while proc.is_alive():
            try:
                worker_cpu, worker_peak = process_usage(proc)
            except (OSError, FileNotFoundError):
                if not proc.is_alive():
                    break
                raise
            own_cpu, own_peak = process_usage()
            sample.update(worker_cpu_seconds=worker_cpu,
                          supervisor_cpu_seconds=own_cpu - cpu,
                          wall_seconds=time.monotonic() - start,
                          peak_combined_bytes=max(sample["peak_combined_bytes"],
                                                  worker_peak + own_peak))
            if sample["peak_combined_bytes"] > RSS_LIMIT:
                result["reason"] = "rss_limit"
                break
            if sample["wall_seconds"] >= seconds or worker_cpu + own_cpu - cpu >= seconds:
                result["reason"] = "time_limit"
                break
            if not started and parent.poll():
                if parent.recv() != ("ready", proc.pid):
                    raise Stop("invalid_handshake")
                parent.send("start")
                started = True
            time.sleep(0.03)
        else:
            try:
                worker_cpu, worker_peak = process_usage(proc)
                own_cpu, own_peak = process_usage()
                sample.update(worker_cpu_seconds=worker_cpu,
                              supervisor_cpu_seconds=own_cpu - cpu,
                              wall_seconds=time.monotonic() - start,
                              peak_combined_bytes=max(sample["peak_combined_bytes"],
                                                      worker_peak + own_peak))
            except (OSError, FileNotFoundError):
                pass  # Some platforms release the process counters at exit.
            proc.join()
            result["exitcode"] = proc.exitcode
            result["reason"] = ("rss_limit" if sample["peak_combined_bytes"] > RSS_LIMIT
                                else "ok" if started and proc.exitcode == 0 else "worker_exit")
    except Exception as exc:
        result["error_type"] = type(exc).__name__
    finally:
        parent.close()
        child.close()
        if proc.pid is not None:
            if proc.is_alive():
                proc.kill()
            proc.join()
            result["exitcode"] = proc.exitcode
            proc.close()
        result["wall_seconds"] = time.monotonic() - start
        result["supervisor_cpu_seconds"] = time.process_time() - cpu
    return result
