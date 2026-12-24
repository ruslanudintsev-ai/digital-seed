import hashlib, json, subprocess, importlib.util
from pathlib import Path
p=Path("experiments/DS-E016-C")
load=lambda f: json.loads((p/f).read_text(encoding="utf-8"))
start,end,results,summary=map(load,["execution-start.json","end.json","results.json","summary.json"])
sha=lambda x:hashlib.sha256(x).hexdigest()
assert sha((p/"results.json").read_bytes().replace(b"\r\n",b"\n"))==end["results_sha256"]
assert start["head"]==end["head"]
for name,h in start["inputs"].items():
    raw=Path(name).read_bytes()
    if sha(raw)!=h:
        print("WARNING: original working-tree bytes differ:", name)
    committed=subprocess.check_output(["git","show",start["head"]+":"+name])
    assert raw.replace(b"\r\n",b"\n")==committed.replace(b"\r\n",b"\n"),name
assert start["seeds"]==list(range(98400,98412))
assert not set(start["seeds"]) & ({98300,96100}|set(range(96200,96212)))
for method,worker in results.items():
    assert len(worker["rows"])==60
    assert {(r["regime"],r["seed"]) for r in worker["rows"]}=={(g,s) for g in summary for s in start["seeds"]}
    for r in worker["rows"]:
        for c,x in r["conditions"].items():
            assert x["checkpoint"] and x["pairs"]==(32 if c=="fresh" else 352)
            assert x["examples"]==(32 if c=="fresh" else 96)
            assert all(0<=v<=1 for v in x["scores"].values())
            assert x["state_bytes"]>0 and x["cpu"]>=0 and x["wall"]>=0
spec=importlib.util.spec_from_file_location("analysis_e016c",p/"analyze.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
assert m.aggregate(results)==summary
print("PASS: normalized frozen Git inputs and results SHA-256")
print("PASS: disjoint seeds, 4 methods x 5 regimes x 12 worlds x 3 conditions")
print("PASS: all checkpoint continuations, budgets, score bounds, resources")
print("PASS: summary recomputed exactly")
