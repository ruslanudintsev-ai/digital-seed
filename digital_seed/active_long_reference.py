"""Compare last of 20 spikes and integration refinement across frequencies."""
import argparse,json
from pathlib import Path
from .ion_reference import verified_rows,number,summary

def execute(directory,simulation):
    source=verified_rows(directory/"data_fig1.xlsx")
    results=[]
    for f,conditions in simulation["frequency_results"].items():
        rows=[x for x in source if x.get("species(H=human,M=mouse)")=="H" and number(x.get("frequencyofstimulation,Hz"))==float(f)]
        item={"frequency_hz":int(f),"recording_count":len(rows),"models":{}}
        for dt,r in conditions.items():
            a=r["spikes"]
            item["models"][dt]={"spikes":len(a),"finite":r["finite"],"up_20":a[-1]["up_mv_ms"]/a[0]["up_mv_ms"] if len(a)==20 else None,
                                 "down_20":a[-1]["down_mv_ms"]/a[0]["down_mv_ms"] if len(a)==20 else None}
        item["measured"]={k:summary(number(x.get(field)) for x in rows) for k,field in (("up_20","upstroke_n_20"),("down_20","downstroke_n_20"))}
        a,b=item["models"]["0.005"],item["models"]["0.0025"]
        item["refinement_pp"]={k:100*abs(a[k]-b[k]) if a[k] is not None and b[k] is not None else None for k in ("up_20","down_20")}
        results.append(item)
    return {"scope":"20-pulse extension, no fitting; same-study human whole-cell comparator, modeled compartment and filter differ","rows":results}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("simulation",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(execute(a.directory,json.loads(a.simulation.read_text())),indent=2,allow_nan=False)+"\n",encoding="utf8")