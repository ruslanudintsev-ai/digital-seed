"""Verify the preregistered implementation and all runtime dependencies."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE / "preregistration-v2.json"
FILES = ("experiments/DS-GEN2-LIFE/experiment.py",
         "experiments/DS-GEN2-LIFE/config.json",
         "experiments/DS-GEN2-LIFE/lock.py",
         "experiments/DS-GEN2-LIFE/run.py",
         "experiments/DS-GEN2-LIFE/summarize.py",
         "experiments/DS-GEN2-LIFE/test_experiment.py",
         "experiments/DS-GEN2-LIFE/PROTOCOL.md",
         "experiments/DS-LIFE001/experiment.py",
         "digital_seed/local_mixture.py",
         "digital_seed/lifelong.py")


def hashes():
    # Git may translate line endings on checkout.
    return {f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in FILES}


def verify():
    actual = hashes()
    expected = json.loads(MANIFEST.read_text(encoding="utf8"))["sha256"]
    if actual != expected:
        raise RuntimeError("Preregistration hash mismatch")


if __name__ == "__main__":
    if MANIFEST.exists():
        raise SystemExit("Refusing to overwrite preregistration")
    MANIFEST.write_text(json.dumps({"sha256": hashes()}, indent=2) + "\n", encoding="utf8")
