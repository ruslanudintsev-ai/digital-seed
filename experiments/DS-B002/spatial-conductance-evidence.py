"""Compare experimentally measured patch conductance to model coefficients as distinct quantities."""
import json,math,hashlib,csv,sys
from pathlib import Path
root=Path(sys.argv[1])
def corner(name):
    p=root/name
    rows=list(csv.reader(p.open()))
    assert float(rows[1][0])==1 and float(rows[0][-1])==1
    return float(rows[1][-1]),hashlib.sha256(p.read_bytes()).hexdigest()
na,nsha=corner('318551-gbar_na.csv')
k,ksha=corner('318552-gbar_k.csv')
# Conversion: 1 S/cm2 = 10000 pS/um2. These are maximum fitted coefficients.
Eyal={'soma_Na':3300,'axon_Na':49000,'axon_Kv3_1':19000,'axon_persistent_K':190,'soma_persistent_K':2}
patch={'Na':{'mean':5.9,'sem':.8,'n':17},'K':{'mean':31.2,'sem':4.2,'n':13}}
geom=json.loads(Path(__file__).with_name('human-soma-volume.json').read_text())['morph']
rows=[]
for g in geom:
    a=g['surface_um2']
    rows.append(dict(area_um2=a,volume_um3=g['volume_um3'],patch_Na_nS=patch['Na']['mean']*a/1000,patch_K_nS=patch['K']['mean']*a/1000,eyal_fitted_soma_Na_nS=Eyal['soma_Na']*a/1000))
print(json.dumps(dict(scope='Different experimental/model definitions; ratios are numerical comparisons, not conversion factors or proof that a patch detects all channels.',measured_patch=patch,source_wilbers='10.1126/sciadv.ade3300 Fig5H Table S3',wilbers_single_compartment_fitted_coefficients={'Na':na,'K':k,'Na_sha256':nsha,'K_sha256':ksha},eyal_fitted_coefficients_pS_um2=Eyal,source_eyal='10.3389/fncel.2018.00181 Discussion; rodent-derived kinetics optimized against somatic firing',fitted_Na_to_patch_numeric_ratio=na/patch['Na']['mean'],fitted_K_to_patch_numeric_ratio=k/patch['K']['mean'],eyal_soma_Na_to_patch_numeric_ratio=Eyal['soma_Na']/patch['Na']['mean'],soma_totals=rows),indent=2))
