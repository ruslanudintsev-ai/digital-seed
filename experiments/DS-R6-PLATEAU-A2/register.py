"""Register A2 before generating any designated world."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import psutil
from safety import write_new

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = json.loads((HERE/"config.json").read_text(encoding="utf-8"))
TARGET = set(CFG["dev"] + CFG["test"])
HIST = [
    "experiments/DS-EXPOSURE-FRONTIER/world.py",
    "experiments/DS-EXPOSURE-FRONTIER/models.py",
    "experiments/DS-EXPOSURE-FRONTIER/lock.json",
    "experiments/DS-ADAPTIVE-REPRESENTATION/model.py",
    "research/POPPER-R6-PLATEAU.ru.md",
    "research/POPPER-R6-PLATEAU-REPAIR.ru.md",
    "docs/RESEARCH-ROADMAP-2026-12-24.ru.md",
]
LOCAL = ("diagnostic.py", "report.py", "run.py", "register.py", "safety.py",
         "test_plateau.py", "config.json", "README.ru.md")


def normalized(raw):
    return raw.replace(b"\r\n", b"\n")


def sha(path):
    return hashlib.sha256(normalized(path.read_bytes())).hexdigest()


def git_bytes(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL)


def git(*args):
    return git_bytes(*args).decode("utf-8").strip()


def versions():
    return {"python": sys.version, "numpy": np.__version__, "psutil": psutil.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
            "numpy_build_sha256": hashlib.sha256(repr(np.__config__.CONFIG).encode()).hexdigest()}


def sources():
    paths = [HERE/f for f in LOCAL] + [ROOT/f for f in HIST]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def committed(path):
    try:
        raw = git_bytes("show", "HEAD:"+path.relative_to(ROOT).as_posix())
    except subprocess.CalledProcessError:
        return False
    return normalized(raw) == normalized(path.read_bytes())


def verify():
    lock = json.loads((HERE/"lock.json").read_text(encoding="utf-8"))
    if lock["sources"] != sources() or lock["versions"] != versions() or lock["config"] != CFG:
        raise RuntimeError("registration mismatch")
    if not all(committed(p) for p in [HERE/"lock.json"] + [HERE/f for f in LOCAL]):
        raise RuntimeError("registration must be committed")
    return lock


def historical_check():
    base = ROOT/"experiments/DS-EXPOSURE-FRONTIER"
    old = json.loads((base/"lock.json").read_text(encoding="utf-8"))
    for path, expected in old["normalized_sha256"].items():
        if sha(base/path) != expected:
            raise RuntimeError("historical exposure mismatch")
    for path, expected in old["repository_normalized_sha256"].items():
        if sha(ROOT/path) != expected:
            raise RuntimeError("historical repository mismatch")
    old_lock = json.loads(git_bytes("show", "3c71cc8:experiments/DS-R6-PLATEAU/lock.json"))
    for path, expected in old_lock["sources"].items():
        raw = git_bytes("show", "3c71cc8:"+path)
        if hashlib.sha256(normalized(raw)).hexdigest() != expected:
            raise RuntimeError("original registration mismatch")
    repair = json.loads(git_bytes("show", "4e29dfc:experiments/DS-R6-PLATEAU/results/repair.json"))
    for name, expected in repair["modified_normalized_sha256"].items():
        if sha(ROOT/"experiments/DS-R6-PLATEAU"/name) != expected:
            raise RuntimeError("repair source mismatch")
    return {"exposure_lock": "PASS", "original_3c71cc8": "PASS", "repair_4e29dfc": "PASS"}


def scan():
    pat = re.compile(r"(?<!\d)("+"|".join(map(str, sorted(TARGET)))+r")(?!\d)")
    extensions = {".py", ".json", ".toml", ".md", ".yaml", ".yml"}
    names = git("ls-files", "--cached", "--others", "--exclude-standard").splitlines()
    findings = []
    for name in names:
        p = ROOT/name
        if p.suffix.lower() not in extensions or not p.is_file():
            continue
        raw = p.read_text(encoding="utf-8-sig")
        if p == HERE/"config.json":
            obj = json.loads(raw)
            obj.pop("dev")
            obj.pop("test")
            raw = json.dumps(obj)
        if name == "research/POPPER-R6-PLATEAU-REPAIR.ru.md":
            raw = pat.sub("", raw)
        if pat.search(raw):
            findings.append(name)
    history = git("log", "--all", "--format=%h", "-G", "(^|[^0-9])("+"|".join(map(str, sorted(TARGET)))+")([^0-9]|$)",
                  "--", "*.py", "*.json", "*.toml", "*.md", "*.yaml", "*.yml",
                  ":(exclude)research/POPPER-R6-PLATEAU-REPAIR.ru.md").splitlines()
    old_seeds = set(range(247100, 247103)) | set(range(247200, 247208))
    if findings or history or TARGET & old_seeds:
        raise RuntimeError("seed collision")
    return {"current_collisions": findings, "history_commits": history, "attempt1_overlap": [],
            "scope": "tracked and new source files; reachable Git history; literal digit-boundary search, "
                     "history digit-boundary search; no external launch logs",
            "exceptions": ["config.json dev/test declarations", "repair decision document"]}


def main():
    if (HERE/"lock.json").exists() or (HERE/"results").exists():
        raise RuntimeError("registration or results already exist")
    hist = historical_check()
    freshness = scan()
    lock = {"protocol_commit": "79f733d", "repair_review_commit": "d663da5",
            "original_registration": "3c71cc8", "original_stop": "4e29dfc",
            "base_commit": git("rev-parse", "HEAD"), "sources": sources(), "versions": versions(),
            "historical_checks": hist, "freshness": freshness, "config": CFG,
            "rng_order": "Historical World unchanged; reservoir tag 30; probes 100-103/110-113/120-123; "
                         "random maps 200-203 R then c; H 204; bootstrap 96199",
            "commands": ["python -B -m unittest discover -s tests",
                         "python -B -m unittest discover -s experiments/DS-R6-PLATEAU-A2",
                         "python -B experiments/DS-R6-PLATEAU-A2/register.py",
                         "commit registration before DEV",
                         "python -B experiments/DS-R6-PLATEAU-A2/run.py dev",
                         "python -B experiments/DS-R6-PLATEAU-A2/run.py gate",
                         "commit DEV and gate before TEST",
                         "python -B experiments/DS-R6-PLATEAU-A2/run.py test"],
            "controls": "POPPER-R6-PLATEAU.ru.md and repair review, unchanged",
            "checkpoint": "trained field serialization tested on non-world fixtures; no lifelong continuation claim"}
    write_new(HERE/"lock.json", lock)
    print("A2 registration written. Commit before DEV.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("Registration refused: "+type(exc).__name__) from None
