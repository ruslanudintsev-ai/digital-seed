"""Create the pre-DEV registration once. Never overwrite a lock."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = ("config.json", "world.py", "models.py", "checkpoint.py", "run.py",
         "test_frontier.py", "summarize.py", "register.py", "README.ru.md")
REPO = ("experiments/DS-ADAPTIVE-REPRESENTATION/model.py",
        "research/POPPER-EXPOSURE-FRONTIER.ru.md",
        "docs/RESEARCH-ROADMAP-2026-12-24.ru.md",
        "research/agents/CODEX.md", "research/agents/MENDEL.md")


def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    path = HERE/"lock.json"
    if path.exists():
        raise SystemExit("lock exists; a new registration requires a new experiment")
    cfg = json.loads((HERE/"config.json").read_text(encoding="utf-8"))
    if (sys.version.split()[0], np.__version__, torch.__version__, psutil.__version__) != (
        cfg["python"], cfg["numpy"], cfg["torch"], cfg["psutil"]
    ):
        raise SystemExit("version mismatch")
    cmd = ["git", "log", "--all", "--format=%H", "-G", "13870[0-3]|13880[0-7]", "--",
           "*.py", "*.toml", "*.md", "*manifest*.json", "*lock*.json", "*config*.json",
           ":!research/POPPER-EXPOSURE-FRONTIER.ru.md",
           ":!research/MENDEL-EXPOSURE-FRONTIER.ru.md",
           ":!experiments/DS-EXPOSURE-FRONTIER/**"]
    matches = subprocess.check_output(cmd, cwd=ROOT, text=True).splitlines()
    if matches:
        raise SystemExit("seed collision in Git history: " + repr(matches))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    lock = {"protocol": cfg["protocol"], "base_commit": head,
            "normalized_sha256": {f: sha(HERE/f) for f in FILES},
            "repository_normalized_sha256": {f: sha(ROOT/f) for f in REPO},
            "seed_history_scan": {"command": cmd, "matching_commits": matches,
              "scope": "literal seeds in source, Markdown, TOML and named manifest/lock/config JSON; plan excluded"},
            "versions": {"python": sys.version, "numpy": np.__version__,
                         "torch": torch.__version__, "psutil": psutil.__version__},
            "platform": {"os": platform.platform(), "processor": platform.processor(),
                         "logical_cpus": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total},
            "execution": {"device": "cpu", "blas_threads": 1, "torch_intra": 1, "torch_inter": 1,
             "methods": ["r6", "ridge", "gru", "transformer"],
             "arms": ["diverse", "limited"], "worlds": "seed ascending, sequential",
             "rng": "PCG64 SeedSequence([seed,tag]); Q 1, primitives 2, w/u 3, keys 4, signs 5, noise 6, limited 7; neural 80/81, R6 30; probes 100..103/110..113/120..123",
             "draw_order": "key rejection, signs in slot order, frame a background/noise then frame b background/noise; shared draws across arms",
             "commands": ["python -B run.py check", "python -B run.py dev",
                          "commit decision and dev results", "python -B run.py test",
                          "python -B run.py report"],
             "checkpoint": "atomic JSON/NPZ outside Git, allow_pickle=False, 64-step new-process comparison",
             "energy": "NOT_MEASURED"}}
    path.write_text(json.dumps(lock, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(path.name, sha(path))


if __name__ == "__main__":
    main()

