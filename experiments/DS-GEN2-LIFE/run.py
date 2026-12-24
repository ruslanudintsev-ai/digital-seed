"""Run one method at a time. No test run without a verified preregistration."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lock import verify
from experiment import CFG, METHODS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("dev", "test"))
    args = p.parse_args()
    verify()
    for name in METHODS:
        dest = HERE / f"{args.split}-{name}.json"
        if dest.exists():
            raise SystemExit(f"Refusing to overwrite {dest.name}")
        budget = CFG["cpu_limit"] - 10  # conservative charge for dev-attempt1
        if args.split == "test":
            dev = json.loads((HERE / f"dev-{name}.json").read_text(encoding="utf8"))
            if not dev["complete"]:
                raise SystemExit("Incomplete development run")
            budget -= dev["cost"]["cpu"]
        subprocess.run([sys.executable, "-B", str(HERE / "experiment.py"),
                        name, args.split, str(budget)], check=True, timeout=900)
        print(f"{args.split} {name} complete", flush=True)


if __name__ == "__main__":
    main()
