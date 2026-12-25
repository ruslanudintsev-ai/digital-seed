"""Verify the public A2 archive without requiring the private Git history.

The original audit's metric computation is reused unchanged. Only its
Git-history-dependent provenance check is replaced with archive checks.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/DS-R6-PLATEAU-A2"
OUT = HERE / "results"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def child(root, name):
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()), "unsafe archive path")
    return path


def verify_files():
    inventory = read(HERE / "archive-inventory.json")
    require(bool(inventory), "empty archive inventory")
    for name, expected in inventory.items():
        require(digest(child(ROOT, name).read_bytes()) == expected, "archive byte hash: " + name)
    lock = read(HERE / "lock.json")
    for name, expected in lock["sources"].items():
        raw = child(ROOT, name).read_bytes().replace(b"\r\n", b"\n")
        require(digest(raw) == expected, "normalized source hash: " + name)
    gate = read(OUT / "gate.json")
    manifest = read(OUT / "manifest.json")
    lock_sha = digest((HERE / "lock.json").read_bytes())
    require(gate["decision"] == "PASS", "gate decision")
    require(gate["lock_sha256"] == manifest["lock_sha256"] == lock_sha, "lock hash")
    require(lock["config"] == read(HERE / "config.json"), "registered config")
    actual = {p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file()}
    require(actual == set(manifest["sha256"]) | {"manifest.json"}, "result inventory")
    require(all(manifest["sha256"].get(k) == v for k, v in gate["dev_artifacts"].items()),
            "DEV artifacts agree with final manifest")
    for entries in (gate["dev_artifacts"], manifest["sha256"]):
        for name, expected in entries.items():
            require(digest(child(OUT, name).read_bytes()) == expected, "result hash: " + name)
    return len(lock["sources"]), len(manifest["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true",
                        help="Replay only already-opened TEST 8747200 into a temporary directory")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("a2_archive_audit", HERE / "audit_popper.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    audit.provenance = verify_files
    if args.repeat:
        import sys
        sys.path.insert(0, str(HERE))
    audit.main(args.repeat)
    print("PASS portable archive checks; original Git chronology requires private objects")


if __name__ == "__main__":
    main()
