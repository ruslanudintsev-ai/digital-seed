"""Compare five fixed frequencies to published human cohort data; no fit."""
import argparse,json
from pathlib import Path
from .ion_reference import verified_rows,number,summary

def execute(directory, simulation):
    source=verified_rows(directory/"data_fig1.xlsx")
    result=[]
    for f,r in simulation["frequency_results"].items():
        rows=[x for x in source if x.get("species(H=human,M=mouse)")=="H" and number(x.get("frequencyofstimulation,Hz"))==float(f)]
        a=r["spikes"]
        if len({x["filename"] for x in rows})!=len(rows):raise ValueError("duplicate")
        item={"frequency_hz":int(f),"recording_count":len(rows),"simulated_spikes":len(a),"finite":r["finite"]}
        for k,field in (("up","upstroke_n_5"),("down","downstroke_n_5")):
            item[k]={"measured":summary(number(x.get(field)) for x in rows),"model":a[-1][k+"_mv_ms"]/a[0][k+"_mv_ms"] if len(a)==5 else None}
        result.append(item)
    return {"scope":"processed same-study human 40-Hz comparison extended to 10/25/55/70 Hz, no parameter changes; distinct geometry and filter conventions",
            "source":"Wilbers Fig 1 verified data_fig1.xlsx, native-cell-frequency.json","rows":result}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("simulation",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(execute(a.directory,json.loads(a.simulation.read_text())),indent=2,allow_nan=False)+"\n",encoding="utf8")