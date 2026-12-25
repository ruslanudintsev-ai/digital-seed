"""Phase-scoped review validation. No environment or learner dependencies."""
import hashlib
import json
from pathlib import Path
import re

BASE_FIELDS = {"reviewer", "decision", "lock_sha256", "phases", "evidence"}
BINDING_FIELDS = {"dev_receipt_sha256", "results_sha256", "trace_sha256"}


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def verify_scope(review, lock, phase):
    if phase not in ("dev", "test") or not isinstance(review, dict):
        raise ValueError("invalid review scope")
    fields = BASE_FIELDS | (BINDING_FIELDS if phase == "test" else set())
    if set(review) != fields:
        raise ValueError("unexpected or missing review fields")
    if (review["reviewer"] != "POPPER" or review["decision"] != "PASS"
            or not is_sha256(lock) or review["lock_sha256"] != lock
            or review["phases"] != [phase]
            or not isinstance(review["evidence"], str) or not review["evidence"].strip()):
        raise ValueError("independent POPPER PASS for exact lock and phase required")
    if phase == "test" and not all(is_sha256(review[k]) for k in BINDING_FIELDS):
        raise ValueError("invalid TEST binding hashes")


def load_review(path, lock, phase):
    raw = Path(path).read_bytes()
    review = json.loads(raw)
    verify_scope(review, lock, phase)
    return review, hashlib.sha256(raw).hexdigest()


def verify_binding(review, actual):
    if set(actual) != BINDING_FIELDS or any(review.get(k) != actual[k] for k in BINDING_FIELDS):
        raise ValueError("TEST review does not bind exact DEV receipt, results and trace bytes")
