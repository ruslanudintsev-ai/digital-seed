"""Local, explicitly managed lifecycle for a synthetic engineering control."""
import argparse
from contextlib import contextmanager
import ctypes
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import subprocess
import sys
import tempfile
import time
import tracemalloc
from uuid import UUID, uuid4

from .plasticity import PairRule

SCHEMA = 2
CONTROL = "control-pair-rule-v1"
MAX_BYTES = 64 * 1024 * 1024
READ_BLOCK_BYTES = 64 * 1024


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, low=0, high=2**63 - 1):
    return type(value) is int and low <= value <= high


def number(value, low, high):
    return type(value) in (int, float) and low <= value <= high and math.isfinite(value)


def uuid_ok(value):
    try:
        u = UUID(value)
        return type(value) is str and str(u) == value and u.version == 4
    except (ValueError, TypeError, AttributeError):
        return False


def hash_ok(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def fields(value, names):
    require(type(value) is dict and set(value) == set(names.split()), "Invalid fields")


def tuples(value):
    return tuple(tuples(x) for x in value) if isinstance(value, list) else value


class PairControl:
    """Synthetic control around PairRule, with a reproducible random clock."""
    def __init__(self, seed):
        require(integer(seed), "Invalid control seed")
        self.seed = seed
        self.rng = random.Random(seed)
        self.rule = PairRule(0.0)
        self.clock = 0.0

    def observe(self, events):
        require(type(events) is list and 1 <= len(events) <= 16
                and all(type(e) is str and e in ("pre", "post") for e in events),
                "Expected 1–16 pre/post events")
        for event in events:
            self.clock += self.rng.choice((1.0, 2.0))
            self.rule.event(event, self.clock)
        return self.rule.w

    def state(self):
        return {"seed": self.seed, "rng": self.rng.getstate(), "clock": self.clock, "rule": vars(self.rule)}

    def summary(self):
        return {"weight": self.rule.w}

    def update_count(self):
        return sum(entry["before"] != entry["after"] for entry in self.rule.log)

    @classmethod
    def restore(cls, state, actions):
        fields(state, "seed rng clock rule")
        require(integer(state["seed"]), "Invalid control seed")
        obj = cls(state["seed"])
        r = state["rule"]
        fields(r, "w rule soft maximum ap am tau pre post log time")
        require(r["rule"] == "stdp" and type(r["rule"]) is str and r["soft"] is True
                and all(number(r[k], v, v) for k, v in
                        (("maximum", 500), ("ap", 30), ("am", 36), ("tau", 20))),
                "Invalid control configuration")
        require(number(r["w"], 0, 500) and number(state["clock"], 0, 2**53)
                and number(r["time"], -1, 2**53), "Invalid control numbers")
        require(type(r["log"]) is list and actions <= len(r["log"]) <= 16 * actions,
                "Invalid event count")
        last, weight = -1, 0.0
        for entry in r["log"]:
            fields(entry, "t_ms event before after raw_delta")
            t, event = entry["t_ms"], entry["event"]
            expected_time = (0 if last == -1 else last) + obj.rng.choice((1.0, 2.0))
            require(number(t, 1, 2**53) and t == expected_time, "Invalid event time")
            require(type(event) is str and event in ("pre", "post")
                    and number(entry["before"], 0, 500) and entry["before"] == weight
                    and number(entry["after"], 0, 500)
                    and number(entry["raw_delta"], -2**53, 2**53), "Invalid event log")
            # Recompute the control to validate traces, deltas and weights together.
            obj.rule.event(event, t)
            require(obj.rule.log[-1] == entry, "Inconsistent event log")
            last, weight = t, entry["after"]
        expected = vars(obj.rule)
        require(encode(expected) == encode(r), "Inconsistent control state")
        require(state["clock"] == (last if r["log"] else 0), "Inconsistent clock")
        try:
            rng = tuples(state["rng"])
            require(type(rng) is tuple and len(rng) == 3 and rng[0] == 3
                    and rng[2] is None and type(rng[1]) is tuple and len(rng[1]) == 625
                    and all(integer(x, 0, 2**32 - 1) for x in rng[1][:-1])
                    and integer(rng[1][-1], 0, 624), "Invalid RNG state")
            require(rng == obj.rng.getstate(), "Inconsistent RNG state")
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid RNG state") from exc
        obj.clock = state["clock"]
        return obj


def control_events(context):
    return {"A": ["pre", "post"], "B": ["post", "pre"]}[context]


ADAPTERS = {CONTROL: PairControl}


class Instance:
    def __init__(self, seed, adapter=CONTROL):
        require(type(adapter) is str and adapter in ADAPTERS, "Unknown adapter")
        self.id = str(uuid4())
        self.parent = None
        self.adapter = adapter
        self.learner = ADAPTERS[adapter](seed)
        self.experience = self.actions = self.revision = 0
        self.environment = self.recovery = self.committed_digest = None

    def step(self, environment, events):
        require(type(environment) is str and 0 < len(environment) <= 128, "Invalid environment")
        action = self.learner.observe(events)
        self.environment = environment
        self.experience += 1
        self.actions += 1
        return action

    def state(self, revision=None):
        return {"schema": SCHEMA, "id": self.id, "parent": self.parent,
                "adapter": self.adapter, "learner": self.learner.state(),
                "experience": self.experience, "actions": self.actions,
                "environment": self.environment, "recovery": self.recovery,
                "revision": self.revision if revision is None else revision}

    @classmethod
    def restore(cls, state):
        fields(state, "schema id parent adapter learner experience actions environment recovery revision")
        require(type(state["schema"]) is int and state["schema"] == SCHEMA
                and type(state["adapter"]) is str and state["adapter"] in ADAPTERS,
                "Unsupported checkpoint schema or adapter")
        require(uuid_ok(state["id"]), "Invalid instance UUID")
        p = state["parent"]
        if p is not None:
            fields(p, "id revision sha256")
            require(uuid_ok(p["id"]) and p["id"] != state["id"] and integer(p["revision"], 1)
                    and hash_ok(p["sha256"]), "Invalid parent")
        require(all(integer(state[k]) for k in ("experience", "actions", "revision"))
                and state["actions"] == state["experience"], "Invalid checkpoint counters")
        env = state["environment"]
        require((env is None and state["experience"] == 0) or
                (type(env) is str and 0 < len(env) <= 128 and state["experience"] > 0),
                "Invalid environment")
        rec = state["recovery"]
        if rec is not None:
            fields(rec, "from_revision from_sha256 replaced_revision replaced_sha256")
            require(integer(rec["from_revision"], 1) and integer(rec["replaced_revision"], 1)
                    and rec["from_revision"] < rec["replaced_revision"] < state["revision"]
                    and hash_ok(rec["from_sha256"]) and hash_ok(rec["replaced_sha256"]),
                    "Invalid recovery record")
        obj = cls.__new__(cls)
        for key in ("id", "parent", "adapter", "experience", "actions", "environment", "revision", "recovery"):
            setattr(obj, key, state[key])
        obj.learner = ADAPTERS[obj.adapter].restore(state["learner"], obj.actions)
        obj.committed_digest = digest(state)
        return obj

    def fork(self):
        require(self.revision >= 1 and self.committed_digest == digest(self.state()),
                "Fork requires a committed state")
        child = Instance.restore(json.loads(encode(self.state())))
        child.parent = {"id": self.id, "revision": self.revision, "sha256": self.committed_digest}
        child.id = str(uuid4())
        child.revision = 0
        child.recovery = child.committed_digest = None
        return child

def local_path(path):
    raw = Path(os.path.abspath(Path(path).expanduser()))
    # Reject aliases as well as checking the resolved destination.
    for part in (raw, *raw.parents):
        require(not part.is_symlink(), "Reparse points are forbidden")
        if part.exists():
            s = part.lstat()
            require(not stat.S_ISLNK(s.st_mode) and not
                    (getattr(s, "st_file_attributes", 0) & 0x400), "Reparse points are forbidden")
    path = raw.resolve()
    roots = [Path.home() / "OneDrive"]
    roots.extend(Path(os.environ[k]) for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
                 if os.environ.get(k))
    require(not any(path.is_relative_to(root.resolve()) for root in roots), "Cloud sync path forbidden")
    for p in (path, *path.parents):
        require(not (p / ".git").exists() and not
                ((p / "HEAD").is_file() and (p / "objects").is_dir() and (p / "refs").is_dir()),
                "Git worktrees and bare repositories are forbidden")
    return path


@lru_cache(maxsize=1)
def windows_sid():
    out = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"], text=True)
    sid = out.strip().split('","')[-1].strip('"')
    require(re.fullmatch(r"S-1-[0-9-]+", sid) is not None, "Cannot determine current SID")
    return sid


def windows_set_new_owner(path):
    """Set the owner of an object just created by this process.

    Elevated Windows tokens can default to the Administrators group.
    Existing objects must only be verified, never repaired here.
    """
    if os.name == "nt":
        subprocess.run(["icacls", str(path), "/setowner", f"*{windows_sid()}"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def windows_protect_new_directory(directory, sid):
    """Replace the new directory's DACL, including any explicit default ACEs."""
    from ctypes import wintypes as w
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    ptr = ctypes.c_void_p
    adv.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        w.LPCWSTR, w.DWORD, ctypes.POINTER(ptr), ctypes.POINTER(w.DWORD)]
    adv.SetFileSecurityW.argtypes = [w.LPCWSTR, w.DWORD, ptr]
    kernel.LocalFree.argtypes = [ptr]
    sd = ptr()
    sddl = f"D:P(A;OICI;FA;;;{sid})(A;OICI;FA;;;SY)"
    if not adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(sd), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not adv.SetFileSecurityW(str(directory), 0x80000004, sd):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.LocalFree(sd)


def windows_acl(directory, create=False, protected=True):
    """Require a protected DACL granting access only to the user and SYSTEM."""
    from ctypes import wintypes as w
    sid = windows_sid()
    if create:
        windows_set_new_owner(directory)
        windows_protect_new_directory(directory, sid)
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    ptr = ctypes.c_void_p
    adv.GetNamedSecurityInfoW.argtypes = [w.LPWSTR, w.DWORD, w.DWORD, ptr, ptr,
                                          ctypes.POINTER(ptr), ptr, ctypes.POINTER(ptr)]
    adv.GetNamedSecurityInfoW.restype = w.DWORD
    adv.GetSecurityDescriptorControl.argtypes = [ptr, ctypes.POINTER(w.WORD), ctypes.POINTER(w.DWORD)]
    adv.GetSecurityDescriptorDacl.argtypes = [ptr, ctypes.POINTER(w.BOOL), ctypes.POINTER(ptr),
                                              ctypes.POINTER(w.BOOL)]
    adv.GetAclInformation.argtypes = [ptr, ptr, w.DWORD, ctypes.c_int]
    adv.GetAce.argtypes = [ptr, w.DWORD, ctypes.POINTER(ptr)]
    adv.ConvertSidToStringSidW.argtypes = [ptr, ctypes.POINTER(w.LPWSTR)]
    kernel.LocalFree.argtypes = [ptr]
    sd, owner = ptr(), ptr()
    code = adv.GetNamedSecurityInfoW(str(directory), 1, 5, ctypes.byref(owner), None, None, None, ctypes.byref(sd))
    require(code == 0, f"Cannot read directory ACL ({code})")
    try:
        owner_name = w.LPWSTR()
        require(owner.value and adv.ConvertSidToStringSidW(owner, ctypes.byref(owner_name)), "Invalid owner")
        try:
            require(owner_name.value == sid, "State must be owned by current user")
        finally:
            kernel.LocalFree(ctypes.cast(owner_name, ptr))
        control, revision = w.WORD(), w.DWORD()
        present, defaulted, acl = w.BOOL(), w.BOOL(), ptr()
        require(adv.GetSecurityDescriptorControl(sd, ctypes.byref(control), ctypes.byref(revision))
                and (not protected or control.value & 0x1000), "Directory ACL must be protected")
        require(adv.GetSecurityDescriptorDacl(sd, ctypes.byref(present), ctypes.byref(acl),
                                             ctypes.byref(defaulted)) and present.value and acl.value,
                "Directory must have a DACL")
        class AclSize(ctypes.Structure):
            _fields_ = [("count", w.DWORD), ("used", w.DWORD), ("free", w.DWORD)]
        info = AclSize()
        require(adv.GetAclInformation(acl, ctypes.byref(info), ctypes.sizeof(info), 2), "Invalid ACL")
        allowed = set()
        for i in range(info.count):
            ace = ptr()
            require(adv.GetAce(acl, i, ctypes.byref(ace)), "Invalid ACE")
            kind = ctypes.c_ubyte.from_address(ace.value).value
            require(kind == 0, "Unsupported ACL entry")
            name = w.LPWSTR()
            require(adv.ConvertSidToStringSidW(ptr(ace.value + 8), ctypes.byref(name)), "Invalid SID")
            try:
                allowed.add(name.value)
            finally:
                kernel.LocalFree(ctypes.cast(name, ptr))
        require(allowed == {sid, "S-1-5-18"}, "Unexpected directory ACL")
    finally:
        kernel.LocalFree(sd)


def secure_directory(path, create=False):
    made = False
    if create:
        try:
            # Windows 3.12 treats 0700 specially and adds explicit ACEs.
            # Tighten the inherited ACL before writing any data instead.
            path.mkdir(mode=0o777 if os.name == "nt" else 0o700, parents=False)
            made = True
        except FileExistsError:
            pass
    require(path.is_dir(), "Missing state directory")
    local_path(path)
    if os.name == "nt":
        windows_acl(path, made)
    else:
        s = path.stat()
        require(s.st_uid == os.getuid() and not s.st_mode & 0o077, "Directory permissions must be private")


def safe_file(path):
    if path.exists() or path.is_symlink():
        s = path.lstat()
        require(stat.S_ISREG(s.st_mode) and not getattr(s, "st_file_attributes", 0) & 0x400
                and s.st_nlink == 1, "Unsafe state file")
        if os.name == "nt":
            windows_acl(path, protected=False)
        else:
            require(s.st_uid == os.getuid() and not s.st_mode & 0o077, "File permissions must be private")


@contextmanager
def writer_lock(directory):
    path = directory / ".writer-lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    except FileExistsError:
        pass
    else:
        os.close(fd)
        windows_set_new_owner(path)
    safe_file(path)
    with path.open("a+b") as lock:
        if os.name != "nt":
            os.chmod(path, 0o600)
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def atomic_write(path, data):
    safe_file(path)
    require(len(data) <= MAX_BYTES, "State exceeds size limit")
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as out:
            name = out.name
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        windows_set_new_owner(name)
        safe_file(Path(name))
        os.replace(name, path)
        name = None
        if os.name != "nt":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if name is not None:
            os.unlink(name)


def read_json(path):
    safe_file(path)
    with path.open("rb") as src:
        data = bytearray()
        while True:
            block = src.read(min(READ_BLOCK_BYTES, MAX_BYTES + 1 - len(data)))
            if not block:
                break
            data.extend(block)
            require(len(data) <= MAX_BYTES, "State exceeds size limit")
    require(len(data) <= MAX_BYTES, "State exceeds size limit")
    def unique(pairs):
        result = {}
        for k, v in pairs:
            require(k not in result, "Duplicate JSON key")
            result[k] = v
        return result
    try:
        return json.loads(data, object_pairs_hook=unique,
                          parse_constant=lambda _: require(False, "Nonfinite JSON number"))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Invalid JSON") from exc


def envelope(value, key):
    return encode({key: value, "sha256": digest(value)})


def unwrap(path, key):
    data = read_json(path)
    fields(data, key + " sha256")
    require(hash_ok(data["sha256"]) and digest(data[key]) == data["sha256"], "Checksum mismatch")
    return data[key]


def read_checkpoint(path):
    return Instance.restore(unwrap(path, "state"))


def anchor_location(directory, create=False):
    root = local_path(directory.parent / ".digital-seed-anchors")
    secure_directory(root, create)
    key = os.path.normcase(str(directory))
    return root / (hashlib.sha256(key.encode()).hexdigest() + ".json")


def identity(directory):
    s = directory.stat()
    require(s.st_ino != 0, "Filesystem directory identity unavailable")
    return [s.st_dev, s.st_ino]


def read_anchor(directory, path):
    a = unwrap(path, "anchor")
    fields(a, "schema path directory id revision sha256 previous")
    require(type(a["schema"]) is int and a["schema"] == 1
            and a["path"] == os.path.normcase(str(directory))
            and type(a["directory"]) is list and len(a["directory"]) == 2
            and all(integer(x, 0, 2**128) for x in a["directory"])
            and a["directory"] == identity(directory) and uuid_ok(a["id"])
            and integer(a["revision"], 1) and hash_ok(a["sha256"])
            and (a["previous"] is None or hash_ok(a["previous"])),
            "Local identity binding mismatch; explicit recovery required")
    return a


def write_anchor(directory, path, obj, checksum, previous):
    a = {"schema": 1, "path": os.path.normcase(str(directory)), "directory": identity(directory),
         "id": obj.id, "revision": obj.revision, "sha256": checksum, "previous": previous}
    atomic_write(path, envelope(a, "anchor"))


def matches(obj, anchor):
    return (obj.id == anchor["id"] and obj.revision == anchor["revision"]
            and obj.committed_digest == anchor["sha256"])


def load(path):
    directory = local_path(path)
    secure_directory(directory)
    with writer_lock(directory):
        anchor = read_anchor(directory, anchor_location(directory))
        obj = read_checkpoint(directory / "checkpoint.json")
        require(matches(obj, anchor), "Checkpoint differs from local anchor; run explicit recovery")
        return obj


def save(instance, path):
    directory = local_path(path)
    require(directory.name.casefold() != ".digital-seed-anchors", "Reserved state directory")
    require(directory.parent.is_dir(), "State parent must already exist")
    secure_directory(directory, create=True)
    if instance.committed_digest is None and instance.revision == 0:
        require(not any(directory.iterdir()), "Destination must be empty for a new instance")
    with writer_lock(directory):
        ap = anchor_location(directory, create=True)
        target = directory / "checkpoint.json"
        safe_file(ap)
        if ap.exists():
            anchor = read_anchor(directory, ap)
            current = read_checkpoint(target)
            require(matches(current, anchor) and instance.id == current.id
                    and instance.committed_digest == current.committed_digest
                    and instance.revision == current.revision and instance.parent == current.parent,
                    "Checkpoint changed or stale writer; explicit recovery required")
            old_log, new_log = current.learner.rule.log, instance.learner.rule.log
            require(instance.experience >= current.experience and new_log[:len(old_log)] == old_log
                    and instance.recovery == current.recovery
                    and instance.learner.seed == current.learner.seed, "History cannot be rewritten")
            previous = current.committed_digest
        else:
            require(instance.committed_digest is None and instance.revision == 0
                    and all(p.name == ".writer-lock" for p in directory.iterdir()),
                    "Missing local anchor or destination already exists")
            previous = None
        state = instance.state(instance.revision + 1)
        # Validate before writing anything, including the complete adapter state.
        Instance.restore(json.loads(encode(state)))
        checksum = digest(state)
        if previous is not None:
            atomic_write(directory / "checkpoint.previous.json", envelope(current.state(), "state"))
        else:
            with (directory / ".gitignore").open("xb") as ignore:
                ignore.write(b"*\n")
            windows_set_new_owner(directory / ".gitignore")
        atomic_write(target, envelope(state, "state"))
        instance.revision += 1
        write_anchor(directory, ap, instance, checksum, previous)
        instance.committed_digest = checksum


def recover(path):
    """Restore the anchor revision or explicitly roll back to its recorded predecessor."""
    directory = local_path(path)
    secure_directory(directory)
    with writer_lock(directory):
        ap = anchor_location(directory)
        anchor = read_anchor(directory, ap)
        target = directory / "checkpoint.json"
        try:
            current = read_checkpoint(target)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            current = None
        if current is not None and matches(current, anchor):
            raise ValueError("Checkpoint already matches anchor; recovery unnecessary")
        backup = read_checkpoint(directory / "checkpoint.previous.json")
        require(backup.id == anchor["id"], "Backup identity mismatch")
        if matches(backup, anchor):
            atomic_write(target, envelope(backup.state(), "state"))
            return backup
        require(backup.committed_digest == anchor["previous"] and backup.revision == anchor["revision"] - 1,
                "No verified recovery revision available")
        backup.recovery = {"from_revision": backup.revision, "from_sha256": backup.committed_digest,
                           "replaced_revision": anchor["revision"], "replaced_sha256": anchor["sha256"]}
        backup.revision = anchor["revision"] + 1
        state = backup.state()
        Instance.restore(json.loads(encode(state)))
        checksum = digest(state)
        atomic_write(target, envelope(state, "state"))
        write_anchor(directory, ap, backup, checksum, anchor["sha256"])
        backup.committed_digest = checksum
        return backup

def peak_working_set():
    """Process lifetime peak resident bytes, when exposed by the OS."""
    if os.name == "nt":
        from ctypes import wintypes as w
        class Counters(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak", "working", "peak_paged", "paged", "peak_nonpaged",
                    "nonpaged", "pagefile", "peak_pagefile")]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = w.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(Counters), w.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.peak
        return None
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except (ImportError, AttributeError, OSError):
        return None


def measured(call):
    owned = not tracemalloc.is_tracing()
    if owned:
        tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        result = call()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        elapsed, used = time.perf_counter() - wall, time.process_time() - cpu
        if owned:
            tracemalloc.stop()
    return result, {"wall_seconds": elapsed, "cpu_seconds": used,
                    "peak_python_bytes": max(0, peak - baseline),
                    "process_peak_resident_bytes": peak_working_set(), "joules": None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path, help="explicit local control directory")
    commands = parser.add_subparsers(dest="command", required=True)
    birth = commands.add_parser("birth", help="create a new synthetic control")
    birth.add_argument("--seed", type=int, default=0)
    commands.add_parser("status")
    run = commands.add_parser("run", help="advance and save synthetic observations")
    run.add_argument("contexts", nargs="+", choices=("A", "B"))
    fork = commands.add_parser("fork", help="create a separately bound experimental copy")
    fork.add_argument("--to", required=True, type=Path)
    commands.add_parser("recover", help="explicitly recover a verified local revision")
    args = parser.parse_args(argv)
    try:
        metrics = {}
        if args.command == "birth":
            require(integer(args.seed, 0, 2**63 - 1), "Invalid seed")
            obj = Instance(args.seed)
            _, metrics["save"] = measured(lambda: save(obj, args.state))
        elif args.command == "recover":
            obj, metrics["recovery"] = measured(lambda: recover(args.state))
        else:
            obj, metrics["load"] = measured(lambda: load(args.state))
        if args.command == "run":
            require(len(args.contexts) <= 1000, "Control run limit is 1000 observations")
            before_events = len(obj.learner.rule.log)
            before_updates = obj.learner.update_count()
            def advance():
                return [obj.step(c, control_events(c)) for c in args.contexts]
            actions, metrics["advance"] = measured(advance)
            _, metrics["save"] = measured(lambda: save(obj, args.state))
            metrics.update(observations=len(actions), actions=len(actions),
                           rule_events=len(obj.learner.rule.log) - before_events,
                           weight_updates=obj.learner.update_count() - before_updates)
        if args.command == "fork":
            obj = obj.fork()
            _, metrics["save"] = measured(lambda: save(obj, args.to))
            directory = local_path(args.to)
        else:
            directory = local_path(args.state)
        result = {"id": obj.id, "parent": obj.parent, "adapter": obj.adapter,
                  "revision": obj.revision, "experience": obj.experience,
                  "actions": obj.actions, "environment": obj.environment,
                  "recovery": obj.recovery, **obj.learner.summary(),
                  "state_sha256": obj.committed_digest,
                  "checkpoint_bytes": (directory / "checkpoint.json").stat().st_size,
                  "measurements": metrics}
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError, OverflowError, subprocess.SubprocessError) as exc:
        print(f"lifelong: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
