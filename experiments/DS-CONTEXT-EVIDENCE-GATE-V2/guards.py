"""Registration, scoped receipts and deterministic resource gate."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = (".gitattributes", "config.json", "PROTOCOL.md", "legacy.py", "learner.py", "experiment.py",
         "guards.py", "run.py", "test_fixture.py")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_bytes(canonical(value) + b"\n")


def registration():
    lock = read(ROOT / "lock.json")
    config = read(ROOT / "config.json")
    dev, test = config["dev_seeds"], config["test_seeds"]
    if (lock.get("version") != 2 or config.get("version") != 2
            or len(dev) != 2 or len(test) != 16 or len(set(dev + test)) != 18
            or set(dev + test) & {251201, 251202, *range(252001, 252017)}):
        raise ValueError("invalid V2 registration or seed separation")
    if set(lock["files"]) != set(FILES):
        raise ValueError("registration file set mismatch")
    for name in FILES:
        if digest((ROOT / name).read_bytes()) != lock["files"][name]:
            raise ValueError("registration changed: " + name)
    return digest((ROOT / "lock.json").read_bytes())


def receipt_check(receipt, scope, reg, gate_hash=None):
    expected = {"role", "reviewer", "independent", "decision", "scope", "registration_sha256"}
    if scope == "TEST":
        expected.add("gate_sha256")
    if not isinstance(receipt, dict) or set(receipt) != expected:
        raise ValueError("missing or malformed POPPER receipt")
    if (scope not in ("DEV", "TEST") or receipt["role"] != "POPPER"
            or receipt["independent"] is not True or receipt["decision"] != "PASS"
            or not isinstance(receipt["reviewer"], str) or not receipt["reviewer"].strip()
            or receipt["scope"] != scope or receipt["registration_sha256"] != reg):
        raise ValueError("POPPER receipt scope or registration mismatch")
    if scope == "TEST" and (not gate_hash or receipt["gate_sha256"] != gate_hash):
        raise ValueError("POPPER receipt gate mismatch")


def make_gate(dev, dev_hash, c, reg):
    if dev.get("status") != "COMPLETE" or dev.get("registration_sha256") != reg or dev.get("scope") != "DEV":
        raise ValueError("complete matching DEV evidence required")
    receipt_check(dev.get("receipt"), "DEV", reg)
    if dev.get("life_count") != len(c["dev_seeds"]) * 4:
        raise ValueError("incomplete DEV lives")
    r = dev["resources"]
    for key in ("cpu_s", "wall_s", "rss_bytes", "state_bytes"):
        if not isinstance(r.get(key), (int, float)) or not 0 < r[key] < float("inf"):
            raise ValueError("invalid resource evidence: " + key)
    scale = len(c["test_seeds"]) / len(c["dev_seeds"])
    forecast = {
        "cpu_s": r["cpu_s"] * (1 + c["margin"] * scale),
        "wall_s": r["wall_s"] * (1 + c["margin"] * scale),
        "rss_bytes": r["rss_bytes"] * c["margin"],
        "state_bytes": r["state_bytes"] * c["margin"],
    }
    limits = {"cpu_s": c["cpu_seconds"], "wall_s": c["wall_seconds"],
              "rss_bytes": c["rss_bytes"], "state_bytes": c["state_bytes"]}
    return {"registration_sha256": reg, "dev_sha256": dev_hash,
            "forecast": forecast, "limits": limits,
            "pass": all(forecast[k] <= limits[k] for k in limits)}


def verify_evidence(dev_path):
    path = Path(dev_path)
    dev = read(path)
    for file, field in (("rows.jsonl", "rows_sha256"), ("summary.json", "summary_sha256")):
        if digest((path.parent / file).read_bytes()) != dev[field]:
            raise ValueError("DEV evidence changed: " + file)
    from experiment import METHODS, REGIMES
    rows = [json.loads(line) for line in (path.parent / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = [(seed, regime) for seed in read(ROOT / "config.json")["dev_seeds"] for regime in REGIMES]
    if [(r["seed"], r["regime"]) for r in rows] != expected:
        raise ValueError("DEV rows incomplete or reordered")
    if any(set(r["methods"]) != set(METHODS) for r in rows):
        raise ValueError("DEV methods incomplete")
    return dev


def authorize(scope, receipt_path, gate_path=None, dev_path=None):
    reg = registration()
    if not receipt_path:
        raise ValueError("independent POPPER receipt required")
    receipt = read(receipt_path)
    if scope == "DEV":
        if gate_path or dev_path:
            raise ValueError("DEV does not accept TEST gate or evidence")
        receipt_check(receipt, scope, reg)
        return reg, receipt, None
    if scope != "TEST" or not gate_path or not dev_path:
        raise ValueError("TEST requires a gate and DEV evidence")
    gate_bytes = Path(gate_path).read_bytes()
    dev_bytes = Path(dev_path).read_bytes()
    gate = json.loads(gate_bytes)
    expected = make_gate(verify_evidence(dev_path), digest(dev_bytes), read(ROOT / "config.json"), reg)
    if gate != expected or not gate["pass"]:
        raise ValueError("gate mismatch or failed resource forecast")
    receipt_check(receipt, "TEST", reg, digest(gate_bytes))
    return reg, receipt, gate
