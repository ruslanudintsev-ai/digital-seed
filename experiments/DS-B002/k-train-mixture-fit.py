"""Constrained aggregate fractions, fit only measured voltage-clamp peak train."""
import json,sys,numpy as np
from scipy.optimize import minimize
from pathlib import Path
src=json.loads(Path(sys.argv[1]).read_text())
obs=np.array(src["observed"]);assert len(obs)==200
idx=np.arange(200)
# Keep first point for normalization, calibrate alternating points 1..100,
# validate interpolation in first 100 and extrapolation 101..200.
train=(idx<100)&(idx%2==0)
test=(idx<100)&(idx%2==1)
later=idx>=100
original=np.array([.51,.34,.15])
rows=[]
for run in src["rows"]:
    basis=np.array([r["basis"] for r in run["entries"]])
    native=np.array([r["native_peak"] for r in run["entries"]])
    def pred(w):
        z=np.einsum("nct,c->nt",basis,w).max(axis=1)
        return z/z[0]
    baseline=pred(original)
    real=native/native[0]
    error=float(np.max(abs(baseline-real)))
    # Native basis must agree; otherwise not fit.
    assert error<.003,error
    def loss(w):return float(np.mean((pred(w)[train]-obs[train])**2))
    opt=minimize(loss,original,bounds=[(0,1)]*3,constraints=[{"type":"eq","fun":lambda w:w.sum()-1}],method="SLSQP",options={"ftol":1e-13,"maxiter":500})
    assert opt.success and abs(sum(opt.x)-1)<1e-7
    fit=pred(opt.x)
    def metrics(y):
        return dict(train_rmse_pp=float(np.sqrt(np.mean((y[train]-obs[train])**2))*100),
                    interpolation_rmse_pp=float(np.sqrt(np.mean((y[test]-obs[test])**2))*100),
                    later_rmse_pp=float(np.sqrt(np.mean((y[later]-obs[later])**2))*100),
                    fifth=float(y[4]),twentieth=float(y[19]),hundredth=float(y[99]),twohundredth=float(y[-1]))
    # Diagnostic ablation is a comparison only, never a fit.
    rows.append(dict(start_ms=run["start_ms"],dt_ms=run["dt_ms"],max_reconstruction_pp=100*error,
                     original=metrics(real),fit=metrics(fit),ablation=metrics(pred([0,0,1])),fractions=opt.x.tolist(),
                     fit_curve=fit.tolist(),native_curve=real.tolist()))
print(json.dumps(dict(protocol="Fixed original activation and two inactivation rates, three nonnegative maximal conductance fractions summing to one. Fit on alternating first 100 measured population mean AP peak ratios only; evaluate omitted points and last 100 same train. Prediction max of weighted current, not weighted maxima. No cell spiking target; not independent recordings. Reconstruction tolerance 0.3pp. Different initial history treated as separate sensitivity, no cherry-picking.",observed=obs.tolist(),rows=rows),indent=2,allow_nan=False))