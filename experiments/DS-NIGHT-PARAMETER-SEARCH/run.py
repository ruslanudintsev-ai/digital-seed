"""Bounded, resumable DEV search. Validation requires a committed ranking."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
import numpy as np
import psutil
import model as m

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CPU_LIMIT = 1800.
RSS_LIMIT = 512 * 1024**2
CUTOFF = datetime.fromisoformat("2026-12-25T07:25:00+05:00").timestamp()
SOURCES = ("model.py", "run.py", "analyze.py", "test_search.py", "PROTOCOL.md")
DEPENDENCIES = ("experiments/DS-E016-B/run.py", "experiments/DS-E016-C/run.py",
                "experiments/DS-CONTINUOUS-LIFE/run.py",
                "experiments/DS-LIFE-EXPOSURE-FEASIBILITY/run.py", "digital_seed/lifelong.py")
BUDGETS = (0, 128, 512, 2000, 10000)
LEVELS = (32, 64, 128)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    return {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p)
            for p in [*(HERE / x for x in SOURCES), *(ROOT / x for x in DEPENDENCIES)]}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def append(path, obj):
    with path.open("ab") as f:
        f.write((json.dumps(obj, separators=(",", ":"), allow_nan=False)+"\n").encode())
        f.flush()
        os.fsync(f.fileno())


def read_rows(path, repair=False):
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        if not repair:
            raise RuntimeError("Incomplete final record: "+str(path))
        data = data[:data.rfind(b"\n")+1]
        path.write_bytes(data)
    return [json.loads(line) for line in data.splitlines() if line]


def key(seed, rank, config):
    return (seed, rank, *config)


def index(rows):
    result = {key(r["seed"], r["rank"], r["config"]): r for r in rows}
    if len(result) != len(rows):
        raise RuntimeError("Duplicate life")
    return result


def metrics(row):
    cps = row["checkpoints"]
    sizes = row["probe_sizes"]
    scores = [[c / sizes[g] for g, c in enumerate(cp["correct"])] for cp in cps]
    level = row["config"][4]
    ends = [next(i for i, cp in enumerate(cps) if cp["phase"] == g and cp["point"] == level)
            for g in range(4)]
    endpoints = [scores[ends[g]][g] for g in range(3)]
    returned = scores[ends[3]][:2]
    drops = [max([0.] + [endpoints[g]-s[g] for i, s in enumerate(scores)
                          if i > ends[g] and len(s) > g]) for g in range(3)]
    sustained = []
    for phase in range(4):
        ids = [i for i, cp in enumerate(cps) if cp["phase"] == phase]
        def good(i):
            return (scores[i][phase] >= .95 if phase < 3 else
                    min(scores[i][:2]) >= .95)
        hit = next(((a, b) for a, b in zip(ids, ids[1:]) if good(a) and good(b)), None)
        def stamp(i):
            return {k: cps[i][k] for k in ("point", "pairs", "cpu")}
        sustained.append(dict(first=stamp(hit[0]) if hit else None,
                              confirmation=stamp(hit[1]) if hit else None,
                              censored=None if hit else stamp(ids[-1])))
    worst = min(*endpoints, *returned)
    drop = max(drops)
    return dict(endpoints=endpoints, returned=returned, drops=drops, worst=worst,
                drop=drop, gate=worst >= .95 and drop <= .05+1e-12,
                sustained=sustained)


def rank_configs(configs, rows, seeds=m.DEV):
    ix = index(rows)
    ranked = []
    for config in sorted(set(map(tuple, configs))):
        lives = [ix[key(s, r, config)] for s in seeds for r in m.RANKS]
        ms = [metrics(x) for x in lives]
        worst = min(x["worst"] for x in ms)
        drop = max(x["drop"] for x in ms)
        mean = sum(sum(x["endpoints"])/3 for x in ms)/len(ms)
        # Worst-world endpoint less worst retention drop, then quality and cost.
        score = (round(worst-drop, 12), round(worst, 12), -round(drop, 12),
                 round(mean, 12), -(config[3]+40*config[4]))
        ranked.append(dict(config=config, score=score, worst=worst, drop=drop, mean=mean))
    return sorted(ranked, key=lambda x: (tuple(x["score"]), tuple(map(str, x["config"]))), reverse=True)


def stage1():
    out = [m.BASE]
    for r in (3, 9, 12):
        out.append((r, .1, 16, 0, 128, "temporal"))
    for reg in (.01, 1.):
        out.append((6, reg, 16, 0, 128, "temporal"))
    for refresh in (4, 64):
        out.append((6, .1, refresh, 0, 128, "temporal"))
    return out


def stage2(rows):
    top = rank_configs(stage1(), rows)[:3]
    bases = {tuple(x["config"][:3]) for x in top} | {m.BASE[:3]}
    return [(*b, p, 64, "temporal") for b in sorted(bases) for p in BUDGETS]


def stage3(rows):
    top = rank_configs(stage2(rows), rows)[:3]
    bases = {(tuple(x["config"][:3]), x["config"][3]) for x in top}
    bases |= {(m.BASE[:3], p) for _, p in bases.copy()}
    return [(*b, p, l, "temporal") for b, p in sorted(bases) for l in LEVELS]


def validation_configs(selected):
    r, reg, refresh, passive, level, _ = selected
    return list(dict.fromkeys([tuple(selected), (6, .1, 16, passive, level, "temporal"),
        (6, .1, 16, 0, level, "temporal"), (6, .1, 16, passive, level, "raw_nn"),
        (6, .1, 16, passive, level, "raw_ridge"),
        (r, reg, refresh, passive, level, "temporal_ridge")]))


def prereg():
    return dict(sources=hashes(), python=sys.version, numpy=np.__version__, psutil=psutil.__version__,
                platform=platform.platform(), dev=m.DEV, validation=m.VALID, ranks=m.RANKS,
                cpu_limit=CPU_LIMIT, rss_limit=RSS_LIMIT, cutoff="2026-12-25T07:25:00+05:00",
                blas_threads=1, energy="NOT_MEASURED", points=m.POINTS,
                stage1=stage1(), budgets=BUDGETS, levels=LEVELS,
                ranking="lexicographic worst endpoint minus max drop, worst endpoint, negative max drop, mean initial endpoints, negative pairs; string tie break")


def register():
    path = HERE / "prereg.json"
    if path.exists():
        raise RuntimeError("Registration exists")
    write(path, prereg())


def verify():
    saved = json.loads((HERE/"prereg.json").read_text(encoding="utf-8"))
    if json.dumps(saved, sort_keys=True) != json.dumps(prereg(), sort_keys=True):
        raise RuntimeError("Registered source or environment changed")
    for path in (*[str((HERE / p).relative_to(ROOT)).replace("\\", "/") for p in SOURCES],
                 *DEPENDENCIES, str((HERE/"prereg.json").relative_to(ROOT)).replace("\\", "/")):
        committed = subprocess.check_output(["git", "show", "HEAD:"+path], cwd=ROOT)
        if committed.replace(b"\r\n", b"\n") != (ROOT/path).read_bytes().replace(b"\r\n", b"\n"):
            raise RuntimeError("Commit registered input first: "+path)


def jobs(configs, seeds):
    configs = sorted(set(map(tuple, configs)), key=lambda x: tuple(map(str, x)))
    return [(s, r, c) for s in seeds for r in m.RANKS for c in configs]


def worker(stage):
    if stage == "validation":
        lock = json.loads((HERE/"ranking.json").read_text(encoding="utf-8"))
        configs, seeds, filename = validation_configs(lock["selected"]), m.VALID, "validation.jsonl"
    else:
        dev = read_rows(HERE/"dev.jsonl", repair=True)
        configs = {"stage1": lambda: stage1(), "stage2": lambda: stage2(dev),
                   "stage3": lambda: stage3(dev)}[stage]()
        seeds, filename = m.DEV, "dev.jsonl"
    path = HERE/filename
    existing = index(read_rows(path, repair=True))
    previous, data = None, None
    for seed, rank, config in jobs(configs, seeds):
        k = key(seed, rank, config)
        if k in existing:
            continue
        if previous != (seed, rank):
            data = None
            data = m.world(seed, rank)
            previous = seed, rank
        row = m.life(seed, rank, config, data)
        row["stage"] = stage
        append(path, row)
        print(stage, seed, rank, config, flush=True)


def ledger():
    return read_rows(HERE/"sessions.jsonl", repair=True)


def run_stage(stage):
    entries = ledger()
    used = sum(e["cpu"] for e in entries)
    if used >= CPU_LIMIT or time.time() >= CUTOFF:
        raise RuntimeError("Budget exhausted")
    active = HERE/"active.json"
    if active.exists():
        old = json.loads(active.read_text(encoding="utf-8"))
        try:
            p = psutil.Process(old["pid"])
            if abs(p.create_time()-old["created"]) < .01 and p.is_running():
                raise RuntimeError("Previous worker still running")
        except psutil.NoSuchProcess:
            pass
        append(HERE/"sessions.jsonl", dict(stage=old["stage"], cpu=old["cpu"]+2.,
            wall=0., peak_rss=old["peak_rss"], status="RECOVERED_ESTIMATE"))
        active.unlink()
        used = sum(e["cpu"] for e in ledger())
    start, cpu0 = time.perf_counter(), time.process_time()
    proc = subprocess.Popen([sys.executable, str(HERE/"run.py"), "--worker", stage],
                            cwd=ROOT, stdout=None)
    monitor = psutil.Process(proc.pid)
    try:
        if os.name == "nt":
            monitor.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            monitor.nice(10)
    except (psutil.Error, OSError):
        pass
    created = monitor.create_time()
    peak, cpu, status = 0, 0., "COMPLETE"
    last = 0.
    try:
        while proc.poll() is None:
            try:
                t = monitor.cpu_times()
                cpu = t.user+t.system
                peak = max(peak, monitor.memory_info().rss)
            except psutil.NoSuchProcess:
                break
            if time.monotonic()-last > 1:
                write(active, dict(pid=proc.pid, created=created, stage=stage, cpu=cpu, peak_rss=peak))
                last = time.monotonic()
            if used+cpu+time.process_time()-cpu0 >= CPU_LIMIT-1 or peak >= RSS_LIMIT or time.time() >= CUTOFF:
                status = "RESOURCE_LIMIT"
                proc.kill()
                break
            time.sleep(.05)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        # Windows can retain the process handle after exit.
        try:
            t = monitor.cpu_times()
            cpu = max(cpu, t.user+t.system)
        except psutil.Error:
            cpu += .1
        if status == "COMPLETE" and proc.returncode:
            status = "WORKER_ERROR"
        append(HERE/"sessions.jsonl", dict(stage=stage, cpu=cpu+time.process_time()-cpu0,
            wall=time.perf_counter()-start, peak_rss=peak, status=status))
        if active.exists():
            active.unlink()
    if status != "COMPLETE":
        raise RuntimeError(status)


def lock_ranking():
    rows = read_rows(HERE/"dev.jsonl")
    ranked = rank_configs(stage3(rows), rows)
    out = dict(selected=ranked[0]["config"], ranking=ranked,
               dev_sha256=digest(HERE/"dev.jsonl"),
               prereg_sha256=digest(HERE/"prereg.json"))
    write(HERE/"ranking.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--worker", choices=("stage1", "stage2", "stage3", "validation"))
    a = ap.parse_args()
    if a.register:
        register()
    elif a.worker:
        worker(a.worker)
    elif a.search:
        verify()
        if (HERE/"ranking.json").exists():
            raise RuntimeError("Ranking already locked")
        for s in ("stage1", "stage2", "stage3"):
            run_stage(s)
        lock_ranking()
    elif a.validate:
        verify()
        lock = json.loads((HERE/"ranking.json").read_text(encoding="utf-8"))
        path = str((HERE/"ranking.json").relative_to(ROOT)).replace("\\", "/")
        committed = subprocess.check_output(["git", "show", "HEAD:"+path], cwd=ROOT)
        if committed.replace(b"\r\n", b"\n") != (HERE/"ranking.json").read_bytes().replace(b"\r\n", b"\n"):
            raise RuntimeError("Commit ranking before validation")
        if lock["dev_sha256"] != digest(HERE/"dev.jsonl"):
            raise RuntimeError("DEV results changed")
        run_stage("validation")
    else:
        ap.error("select --register, --search, or --validate")


if __name__ == "__main__":
    main()
