"""Exclusive artifacts and conservative JSON validation for A2."""
import hashlib
import json
import re

ABSOLUTE = re.compile(r"(?i)(?:[a-z]:[\\/]|\\\\[^\s\\]+\\|(?:^|[\s\"'])/(?:users|home|tmp|private|var|mnt|root)/)")
PRIVATE = re.compile(r"(?i)(?:-----BEGIN .*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-)[a-z0-9_]{12,})")


def validate(value):
    if isinstance(value, str):
        if ABSOLUTE.search(value) or PRIVATE.search(value):
            raise ValueError("unsafe JSON string")
    elif isinstance(value, dict):
        for k, v in value.items():
            validate(k)
            validate(v)
    elif isinstance(value, (list, tuple)):
        for item in value:
            validate(item)


def write_new(path, obj):
    validate(obj)
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(data)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
