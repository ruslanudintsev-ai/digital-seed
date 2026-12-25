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
    for name in ("registration.v1.json","registration.v2.json","config.v2.json","failure.v2.json",
                 "registration.v3.json","config.v3.json","failure.v3.json"):
        local[name]=filehash(HERE/name)
    sources=["experiments/DS-EXPOSURE-FRONTIER/world.py",
             "experiments/DS-EXPOSURE-FRONTIER/models.py",
             "experiments/DS-ADAPTIVE-REPRESENTATION/model.py"]
    deps={}
    for name in ("numpy","torch","psutil"):
        d=md.distribution(name)
        record=d.read_text("RECORD")
        if record is None: raise RuntimeError("missing distribution RECORD: "+name)
        deps[name]={"version":d.version,"record_sha256":digest(record.encode())}
    protocols=["research/POPPER-ONLINE-PAIR.ru.md","research/MENDEL-ONLINE-PAIR.ru.md"]
    return {"local":local,"historical":{p:filehash(ROOT/p) for p in sources},
            "protocols":{p:filehash(ROOT/p) for p in protocols},
            "dependencies":deps,"python":sys.version,"platform":platform.platform()}
def main():
    if sys.argv[1:]==["--check"]:
        reg=json.loads(REG.read_text(encoding="utf-8"))
        cfg=json.loads((HERE/"config.json").read_text(encoding="utf-8"))
        if reg["manifest"]!=manifest() or any(reg[k]!=cfg[k] for k in ("dev_seeds","test_seeds")):
            raise SystemExit("manifest mismatch")
        print("registration verified"); return
    if sys.argv[1:]!=["--revise"]:
        raise SystemExit("use --revise or --check")
    if not REG.exists() or filehash(REG)!=filehash(HERE/"registration.v3.json"):
        raise SystemExit("revision requires exact archived v3 predecessor")
    cfg=json.loads((HERE/"config.json").read_text(encoding="utf-8"))
    previous=json.loads((HERE/"registration.v3.json").read_text(encoding="utf-8"))
    old=set(previous["dev_seeds"]+previous["test_seeds"])
    for name in ("registration.v1.json","registration.v2.json"):
        earlier=json.loads((HERE/name).read_text(encoding="utf-8"))
        old.update(earlier["dev_seeds"]+earlier["test_seeds"])
    new=cfg["dev_seeds"]+cfg["test_seeds"]
    if len(set(new))!=len(new) or old.intersection(new):
        raise SystemExit("seed overlap")
    reg={"revision":4,"history":{
        "previous":"registration.v3.json",
        "previous_sha256_lf":filehash(HERE/"registration.v3.json"),
        "code_commit":"7e87b23fb589ba30f5a648d732289454d6b99c63",
        "failure":"failure.v3.json",
        "reason":"Normalize reservoir label sum type for checkpoint restoration; retain protocol and prior supervised cost."},
        "manifest":manifest(),"dev_seeds":cfg["dev_seeds"],"test_seeds":cfg["test_seeds"],
        "prior_spent_cpu_wall_s":cfg["prior_spent_cpu_wall_s"],
        "seed_audit":{"origin":"New reserved date-prefixed integers after synthetic v3 review",
            "scope":"Local Git refs and working tree experiments/research/docs; external runs unknown",
            "pattern":"20261225050[1-3]|20261225060[1-8]",
            "commands":["git log --all --format= --name-only -G '20261225050[1-3]|20261225060[1-8]' -- experiments research docs",
                        "git grep -n -E '20261225050[1-3]|20261225060[1-8]' -- experiments research docs"],
            "result":"No matches before revision 4"},
        "commands":previous["commands"]}
    REG.write_text(json.dumps(reg,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__": main()
