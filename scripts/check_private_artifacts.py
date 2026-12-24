"""Reject local instance artifacts in the index or tracked tree."""
import argparse
import os
from pathlib import PurePosixPath
import subprocess
import sys


def forbidden(name):
    parts = PurePosixPath(name.replace("\\", "/").casefold()).parts
    if not parts:
        return False
    base = parts[-1]
    return (".digital-seed-anchors" in parts
            or base in {"checkpoint.json", "checkpoint.previous.json", "experience.jsonl", ".writer-lock"}
            or base.startswith(".pending-")
            or base.endswith((".ckpt", ".safetensors", ".dump", ".dmp"))
            or (base.startswith(("session", "memory", "experience", "checkpoint"))
                and base.endswith(".log")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--staged", action="store_true", help="check staged additions and changes (default)")
    group.add_argument("--tracked", action="store_true", help="check every tracked file in CI")
    args = parser.parse_args(argv)
    command = (["git", "ls-files", "-z"] if args.tracked else
               ["git", "diff", "--cached", "--name-only", "--no-renames", "--diff-filter=ACM", "-z"])
    try:
        paths = subprocess.check_output(command).split(b"\0")
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Git check failed: {exc}", file=sys.stderr)
        return 2
    bad = [os.fsdecode(p) for p in paths if p and forbidden(os.fsdecode(p))]
    for path in bad:
        print(f"Forbidden local artifact: {path}", file=sys.stderr)
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
