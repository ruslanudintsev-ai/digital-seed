"""Strict phase attestations. Review identity is established outside this program."""
import hashlib
import json
from pathlib import Path
import re

BASE = {"reviewer", "decision", "lock_sha256", "phase", "checks", "evidence"}
BIND = {"dev_receipt_sha256", "results_sha256", "trace_sha256"}
CHECKS = {
    "dev": ["protocol", "source_and_controls", "seed_separation", "budget", "boundary"],
    "test": ["protocol", "source_and_controls", "seed_separation", "budget", "boundary",
             "dev_feasibility", "exact_dev_bytes"],
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def verify_scope(review, lock, phase):
    if phase not in CHECKS or not isinstance(review, dict):
        raise ValueError("invalid review scope")
    fields = BASE | (BIND if phase == "test" else set())
    if set(review) != fields:
        raise ValueError("unexpected or missing review fields")
    decision = "AUTHORIZE_DEV" if phase == "dev" else "AUTHORIZE_TEST"
    if (review["reviewer"] != "POPPER" or review["decision"] != decision
            or not is_hash(lock) or review["lock_sha256"] != lock
            or review["phase"] != phase or review["checks"] != CHECKS[phase]
            or not isinstance(review["evidence"], str) or not review["evidence"].strip()):
        raise ValueError("explicit phase-specific POPPER authorization required")
    if phase == "test" and not all(is_hash(review[k]) for k in BIND):
        raise ValueError("invalid TEST binding hashes")


def load_review(path, lock, phase):
    with Path(path).open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise ValueError("review size limit")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate review field")
            result[key] = value
        return result
    review = json.loads(raw, object_pairs_hook=unique)
    verify_scope(review, lock, phase)
    return review, sha(raw)


def verify_binding(review, binding):
    if set(binding) != BIND or any(review.get(k) != binding[k] for k in BIND):
        raise ValueError("TEST review does not bind exact DEV receipt, results and trace bytes")
