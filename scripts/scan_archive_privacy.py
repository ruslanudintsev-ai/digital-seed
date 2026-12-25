"""Scan staged blobs and decoded ZIP/NPZ contents for private data."""
import io
import re
import subprocess
import zipfile

import numpy as np

PATTERNS = {
    "windows absolute path": re.compile(r"(?<![\w\x3a/])[A-Za-z]\x3a[\\/][^\s\"'<>]+"),
    "unix home path": re.compile(r"/(?:home|Users)/[^/\s\"']+/"),
    "private key": re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"),
    "token": re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|"
                        r"AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9]{24,})"),
}


def git(*args):
    return subprocess.check_output(["git", *args])


def inspect(data, name, depth=0):
    if zipfile.is_zipfile(io.BytesIO(data)):
        if depth >= 2:
            raise ValueError("archive nesting limit: " + name)
        findings = []
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(info.file_size for info in archive.infolist()) > 100_000_000:
                raise ValueError("archive size limit: " + name)
            for info in archive.infolist():
                if not info.is_dir():
                    findings.extend(inspect(archive.read(info), name + "/" + info.filename, depth + 1))
        return findings
    if data.startswith(b"\x93NUMPY"):
        array = np.load(io.BytesIO(data), allow_pickle=False)
        if array.dtype.kind in "biufc":
            return []
        if array.dtype.kind not in "US":
            raise ValueError("unexpected array dtype: " + name)
        text = "\n".join(x.decode("utf-8") if isinstance(x, bytes) else str(x)
                         for x in array.flat)
    else:
        text = data.decode("utf-8")
    findings = []
    for label, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            # Exact synthetic rejection fixtures in the frozen unit test.
            if (name == "experiments/DS-R6-PLATEAU-A2/test_plateau.py"
                    and match.group() in ("C:" + "/example/file", "/home" + "/example/")):
                continue
            findings.append((name, label))
    return findings


def main():
    paths = git("diff", "--cached", "--name-only", "--no-renames", "--diff-filter=ACM", "-z").split(b"\0")
    findings = []
    for raw in filter(None, paths):
        name = raw.decode("utf-8")
        findings.extend(inspect(git("show", ":" + name), name))
    for name, label in findings:
        print(f"REVIEW {name}: {label}")
    print(f"Scanned {sum(bool(p) for p in paths)} staged blobs; findings={len(findings)}")
    return bool(findings)


if __name__ == "__main__":
    raise SystemExit(main())
