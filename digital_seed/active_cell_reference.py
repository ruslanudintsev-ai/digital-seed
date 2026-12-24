"""Compare source-inspired 40-Hz cell simulation to processed human Fig.1 data."""
import argparse,json
from pathlib import Path
from .ion_reference import verified_rows,number,summary

def execute(directory, simulation):
    rows=[x for x in verified_rows(directory/"data_fig1.xlsx") if x.get("species(H=human,M=mouse)")=="H" and number(x.get("frequencyofstimulation,Hz"))==40]
    if len({r["filename"] for r in rows})!=len(rows):raise ValueError("duplicate recording")
    def feature(key):
        return summary(number(r.get(key)) for r in rows)
    measured={key:feature(key) for key in ("upstroke_1(mV/ms)","downstroke_1(mV/ms)","upstroke_n_5","downstroke_n_5")}
    sims={}
    for dt,result in simulation["results"].items():
        spikes=result["spikes"]
        if len(spikes)!=5:raise ValueError("unexpected spike count")
        sims[dt]={"upstroke_1_mv_ms":spikes[0]["up_mv_ms"],"downstroke_1_mv_ms":spikes[0]["down_mv_ms"],
                  "upstroke_5_fraction":spikes[-1]["up_mv_ms"]/spikes[0]["up_mv_ms"],
                  "downstroke_5_fraction":spikes[-1]["down_mv_ms"]/spikes[0]["down_mv_ms"]}
    return {"scope":"descriptive comparison, same stimulation frequency/pulse duration/threshold-scaled current; whole-cell versus small modeled compartment; numerical derivative/filter mismatch",
            "source":"Wilbers 2023 Fig 1, 10.34894/L5J0SD v3 verified workbook; native-cell-original.json",
            "recordings":len(rows),"frequency_hz":40,"measured":measured,"model":sims}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("simulation",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(execute(a.directory,json.loads(a.simulation.read_text())),indent=2,allow_nan=False)+"\n",encoding="utf8")