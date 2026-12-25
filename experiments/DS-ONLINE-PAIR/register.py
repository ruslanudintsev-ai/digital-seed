"""Create once or verify the executable registration. Never opens a world."""
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REG=HERE/"registration.json"
def digest(data): return hashlib.sha256(data).hexdigest()
def filehash(p): return digest(p.read_bytes().replace(b"\r\n",b"\n"))
def manifest():
    local={p.name:filehash(p) for p in sorted(HERE.glob("*.py"))}
    local["config.json"]=filehash(HERE/"config.json")
    local["README.ru.md"]=filehash(HERE/"README.ru.md")
    sources=["experiments/DS-EXPOSURE-FRONTIER/world.py",
             "experiments/DS-EXPOSURE-FRONTIER/models.py",
             "experiments/DS-ADAPTIVE-REPRESENTATION/model.py"]
    deps={}
    for name in ("numpy","torch","psutil"):
        d=md.distribution(name)
        record=d.read_text("RECORD")
        if record is None: raise RuntimeError("missing distribution RECORD: "+name)
        deps[name]={"version":d.version,"record_sha256":digest(record.encode())}
    return {"local":local,"historical":{p:filehash(ROOT/p) for p in sources},
            "dependencies":deps,"python":sys.version,"platform":platform.platform()}
def main():
    if sys.argv[1:]==["--check"]:
        if json.loads(REG.read_text(encoding="utf-8"))["manifest"]!=manifest():
            raise SystemExit("manifest mismatch")
        print("registration verified"); return
    if sys.argv[1:]!=["--create"]: raise SystemExit("use --create or --check")
    if REG.exists(): raise SystemExit("registration already exists")
    cfg=json.loads((HERE/"config.json").read_text(encoding="utf-8"))
    REG.write_text(json.dumps({"manifest":manifest(),"dev_seeds":cfg["dev_seeds"],
        "test_seeds":cfg["test_seeds"],"seed_audit":{
        "origin":"reserved date-prefixed integers, selected before any world",
        "scope":"all locally available Git refs and working tree experiments/research/docs; external runs unknown",
        "pattern":"20261225010[1-3]|20261225020[1-8]",
        "commands":["git log --all --format= --name-only -G '20261225010[1-3]|20261225020[1-8]' -- experiments research docs",
                    "git grep -n -E '20261225010[1-3]|20261225020[1-8]' -- experiments research docs"],
        "result":"no matches before registration"},
        "commands":{"fixtures":"python experiments/DS-ONLINE-PAIR/test_fixtures.py",
        "verify":"python experiments/DS-ONLINE-PAIR/register.py --check",
        "dev":"python experiments/DS-ONLINE-PAIR/run.py dev --out <LOCAL_OUT> --review <POPPER_REVIEW>",
        "gate":"python experiments/DS-ONLINE-PAIR/run.py gate --out <LOCAL_OUT>",
        "test":"python experiments/DS-ONLINE-PAIR/run.py test --out <LOCAL_OUT> --review <POPPER_REVIEW>",
        "report":"python experiments/DS-ONLINE-PAIR/run.py report --out <LOCAL_OUT>"}},indent=2)+"\n",encoding="utf-8")
if __name__=="__main__": main()

