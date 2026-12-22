"""Exploratory passive-only fit on the known Allen ingestion pilot.

Positive current sweeps are prediction-only; this is not a donor holdout.
The simulator, spike threshold and refractory period are unchanged.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .allen_protocol import audit, physical
from .allen_pilot_replay import observe
from .neuron import Cell, SPECS


def fit_passive(currents, time_ms, deltas):
    """Joint early step fit to baseline-subtracted negative currents."""
    currents, time_ms, deltas = map(lambda a: np.asarray(a, dtype=float),
                                    (currents, time_ms, deltas))
    if (currents.ndim != 1 or time_ms.ndim != 1 or
            deltas.shape != (len(currents), len(time_ms)) or
            not all(np.all(np.isfinite(a)) for a in (currents,time_ms,deltas)) or
            len(currents)<2 or len(time_ms)<2 or np.any(currents>=0) or np.any(time_ms<=0)):
        raise ValueError("Expected finite negative-current step responses")
    def residual(x):
        resistance, tau = x
        return (currents[:,None]*resistance*.001*
                (-np.expm1(-time_ms[None,:]/tau))-deltas).ravel()
    result = least_squares(residual, [100.,20.], bounds=([10.,2.],[1000.,100.]))
    if not result.success:
        raise ArithmeticError(result.message)
    return dict(R=float(result.x[0]), tau=float(result.x[1]),
                early_rmse_mv=float(np.sqrt(np.mean(result.fun**2))))


def replay(params, phases, dt=.05):
    cell = Cell("lif", params=params, dt=dt)
    parts = [(0.,phases["prepulse"]["start_ms"]),
             (phases["prepulse"]["current_pA"],phases["prepulse"]["duration_ms"]),
             (0.,phases["main"]["start_ms"]-phases["prepulse"]["start_ms"]-
                  phases["prepulse"]["duration_ms"]),
             (phases["main"]["current_pA"],phases["main"]["duration_ms"])]
    onset = sum(round(d/dt)*dt for _,d in parts[:3])
    end = onset + round(parts[-1][1]/dt)*dt
    volts = [cell.y[0]]
    spikes = []
    for amp,duration in parts:
        for _ in range(round(duration/dt)):
            sample = cell.step(amp)
            volts.append(sample["voltage_mv"])
            spikes.extend(sample["spikes_ms"])
    peaks = [s-onset for s in spikes if onset<=s<end]
    isi = np.diff(peaks)
    return dict(spikes=len(peaks), first_ms=peaks[0] if peaks else None,
                early_isi_ms=float(np.mean(isi[:3])) if len(isi)>=6 else None,
                late_isi_ms=float(np.mean(isi[-3:])) if len(isi)>=6 else None,
                delta_mv=observe(np.asarray(volts),1000/dt,onset,end)["delta_mv"])


def execute(path):
    import h5py
    from scipy.signal import find_peaks
    protocol = audit(path)
    rows = [r for r in protocol["sweeps"] if r["classification"]=="recognized"
            and r["phases"]["main"]["duration_ms"]==1000]
    times = np.arange(1.,101.)
    negative, baselines, currents, deltas = [], [], [], []
    with h5py.File(path) as f:
        acq={int(g.attrs["sweep_number"]):g for g in f["acquisition"].values()}
        def read(row):
            return physical(acq[row["sweep"]]["data"], "volts",1000)
        for row in rows:
            m=row["phases"]["main"]
            if m["current_pA"]>=0: continue
            v=read(row); rate=row["rate_hz"]; k=m["start_index"]
            base=float(np.median(v[k-round(20*rate/1000):k]))
            sample=np.interp(times, np.arange(m["end_index"]-k)*1000/rate,v[k:m["end_index"]])
            obs=observe(v,rate,m["start_ms"],m["start_ms"]+m["duration_ms"])
            baselines.append(base); currents.append(m["current_pA"]); deltas.append(sample-base)
            negative.append(dict(sweep=row["sweep"], current_pA=m["current_pA"], **obs))
        fit=fit_passive(currents,times,deltas)
        rest=float(np.median(baselines))
        default=dict(SPECS["lif"].params)
        fitted={**default, "rest":rest,"reset":rest,"R":fit["R"],"tau":fit["tau"]}
        predictions=[]
        for row in rows:
            m=row["phases"]["main"]
            if m["current_pA"]<=0: continue
            v=read(row); rate=row["rate_hz"]
            seg=v[m["start_index"]:m["end_index"]]
            peaks,_=find_peaks(seg,height=0,prominence=25,distance=max(1,round(rate/1000)))
            isi=np.diff(peaks)*1000/rate
            ref=dict(spikes=len(peaks),first_ms=float(peaks[0]*1000/rate) if len(peaks) else None,
                     early_isi_ms=float(np.mean(isi[:3])) if len(isi)>=6 else None,
                     late_isi_ms=float(np.mean(isi[-3:])) if len(isi)>=6 else None)
            predictions.append(dict(sweep=row["sweep"],current_pA=m["current_pA"],human=ref,
                                    default=replay(default,row["phases"]),
                                    passive_fit=replay(fitted,row["phases"])))
        negative.sort(key=lambda r:r["current_pA"]); predictions.sort(key=lambda r:r["current_pA"])
    errors={k:float(np.mean([abs(r[k]["spikes"]-r["human"]["spikes"]) for r in predictions]))
            for k in ("default","passive_fit")}
    return dict(scope="known Allen pilot; negative sweeps only fit; positive stimuli prediction; not independent donor validation",
                sha256=protocol["sha256"], fit_window_ms=[1,100], negative=negative,
                passive_fit=fit,baseline_median_mv=rest,default_params=default,
                fitted_params=fitted,positive=predictions,mean_absolute_spike_count_error=errors)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(execute(a.file),indent=2,allow_nan=False)+"\n",encoding="utf8")
