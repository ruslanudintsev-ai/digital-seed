import json, time, subprocess, sys
from pathlib import Path
p=Path(__file__).resolve().parent
end=time.monotonic()+180
while True:
    try:
        shards=[json.loads((p/f"test-{m}-{s}.json").read_text()) for m in ("temporal","whiten","raw") for s in range(2)]
        if all(len(r["worlds"])==6 and all(not w.get("partial") for w in r["worlds"]) for r in shards):
            break
    except (FileNotFoundError,json.JSONDecodeError):
        pass
    if time.monotonic()>end: raise SystemExit("Incomplete test; preserve partial evidence")
    time.sleep(.5)
for s in range(2):
    for i in range(6):
        ws=[shards[2*j+s]["worlds"][i] for j in range(3)]
        for k in range(4):
            assert len({w["rows"][k]["stream_sha256"] for w in ws})==1
            assert all(w["rows"][k]["n"]==(100,1000,10000,100000)[k] for w in ws)
subprocess.run([sys.executable,str(p/"analyze.py")],check=True)
subprocess.run([sys.executable,str(p/"report.py")],check=True)
summary=json.loads((p/"summary.json").read_text())
assert all(v["cpu_total"]<=300 and v["peak_rss_conservative"]<=512*1024**2 for v in summary.values())
print("Complete",flush=True)
