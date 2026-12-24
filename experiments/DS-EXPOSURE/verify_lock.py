"""Verify frozen bytes; optionally restore line endings in an isolated clean checkout."""
import argparse, hashlib, json, subprocess
from pathlib import Path
p=Path(__file__).resolve().parent
root=p.parents[1]
h=lambda b:hashlib.sha256(b).hexdigest()
ap=argparse.ArgumentParser()
ap.add_argument("--restore-bytes",action="store_true")
args=ap.parse_args()
def check(path,expected):
    data=path.read_bytes()
    if h(data)==expected: return
    rel=path.relative_to(root).as_posix()
    blob=subprocess.check_output(["git","show","HEAD:"+rel],cwd=root)
    lf=blob.replace(b"\r\n",b"\n")
    variants=[lf,lf.replace(b"\n",b"\r\n"),
              lf[:-1]+b"\r\n" if lf.endswith(b"\n") else lf]
    candidate=next((v for v in variants if h(v)==expected),None)
    if candidate is None or not args.restore_bytes or data.replace(b"\r\n",b"\n")!=lf:
        raise SystemExit("Frozen byte mismatch: "+rel)
    path.write_bytes(candidate)
check(p/"test-lock.json",json.loads((p/"test-start.json").read_text())["lock_sha256"])
lock=json.loads((p/"test-lock.json").read_text())
for name,key in (("manifest.json","manifest_sha256"),("gate.json","gate_sha256"),
                 ("test_runner.py","runner_sha256")):
    check(p/name,lock[key])
for name,expected in json.loads((p/"manifest.json").read_text())["inputs"].items():
    check(root/name,expected)
print("Frozen hashes PASS")
