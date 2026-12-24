"""Audit per-record recovery plateaus without additional model fitting."""
import argparse,json
from pathlib import Path
from .ion_reference import verified_rows,number,summary
def execute(directory):
    rows=verified_rows(directory/"data_fig4.xlsx")
    output={}
    for species in ("Human","Mouse"):
        selected=[r for r in rows if r.get("Species")==species and r.get("rec_protocol_name")=="K_IKrecv2_1_h0_DA_0" and number(r.get("rec_tau1")) is not None]
        records=[]
        for r in selected:
            plateau=number(r.get("rec_ss"))
            final=number(r.get("amp1torec_10"))
            records.append(dict(recording=r["Filename"],plateau=plateau,final=final,tau_fast_ms=number(r.get("rec_tau1")),tau_slow_ms=number(r.get("rec_tau2")),final_delay_ms=number(r.get("recdelay_10"))))
        output[species]={"records":records,"plateau_summary":summary(r["plateau"] for r in records),"final_summary":summary(r["final"] for r in records),"plateau_below_90pct":sum(r["plateau"]<.9 for r in records if r["plateau"] is not None),"final_below_90pct":sum(r["final"]<.9 for r in records if r["final"] is not None)}
    return {"scope":"verified processed workbook, published fitting outputs only; not raw traces nor independent calibration", "results":output}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(execute(a.directory),indent=2,allow_nan=False)+"\n")