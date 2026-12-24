"""Generate NMODL diagnostic 70-state joint CaV/BK mechanism from published rates."""
from pathlib import Path
import sys
states=[f'p{i}_{j}' for i in range(7) for j in range(10)]
lines=['NEURON {','  SUFFIX cavbk_diag','  USEION k READ ek WRITE ik','  NONSPECIFIC_CURRENT ica_diag','  RANGE density, distance, ca_scale, bk_scale, pca, pbk, ica_diag, ik','}', 'UNITS { (mV) = (millivolt) (mA) = (milliamp) }','PARAMETER {','  density=0','  distance=0.013','  ca_scale=1','  bk_scale=1','}', 'ASSIGNED { v (mV) ek (mV) ik (mA/cm2) ica_diag (mA/cm2) pca pbk a b ac bc cof cc co }','STATE { '+' '.join(states)+' }','INITIAL {','  '+ '\n  '.join(f'{s}=0' for s in states),'  p0_0=1','}', 'BREAKPOINT {','  SOLVE kinetics METHOD sparse','  pca='+'+'.join(f'p5_{j}' for j in range(10)), '  pbk='+'+'.join(f'p{i}_{j}' for i in range(7) for j in range(5,10)), '  ica_diag=0.0001*density*2.8*pca*(v-60)*ca_scale','  ik=0.0001*density*100*pbk*(v-ek)*bk_scale','}', 'KINETIC kinetics {','  rates(v)']
for i in range(4):
    for j in range(10):
        lines.append(f'  ~ p{i}_{j} <-> p{i+1}_{j} ({4-i}*a, {i+1}*b)')
for j in range(10):
    lines.append(f'  ~ p4_{j} <-> p5_{j} (30,11.25)')
    lines.append(f'  ~ p5_{j} <-> p6_{j} (cof,0.002)')
for i in range(7):
    ca='co' if i==5 else 'cc'
    for j in range(4):
        for off,k in [(0,11.917),(5,1.065)]:
            lines.append(f'  ~ p{i}_{off+j} <-> p{i}_{off+j+1} ({4-j}*{ca},{j+1}*{k})')
    for j,(a,b) in enumerate(zip([5.5,8,2,884,900],[8669,1127,25.2,1013,125.7])):
        lines.append(f'  ~ p{i}_{j} <-> p{i}_{j+5} ({a*.001:.9g}*ac,{b*.001:.9g}*bc)')
lines.extend(['  CONSERVE '+'+'.join(states)+'=1','}', 'PROCEDURE rates(vm (mV)) {','  LOCAL drive, rtf','  UNITSOFF','  rtf=26.72666 : published 37 C kinetics used unchanged at 34 C, uncertainty explicitly retained','  a=3*exp(1.16*vm/rtf)','  b=0.241*exp(-1.94*vm/rtf)','  ac=exp(0.73*vm/rtf)','  bc=exp(-0.58*vm/rtf)','  drive=60-vm','  if (drive<0) { drive=0 }','  cc=0.1','  co=cc+0.0028*drive*1e9/(8*3.141592653589793*250*96485.33212*distance)*exp(-distance/sqrt(250/15000))','  cof=0.0025*(cc+0.0028*drive*1e9/(8*3.141592653589793*250*96485.33212*0.007)*exp(-0.007/sqrt(250/15000)))','  UNITSON','}'])
Path(sys.argv[1]).write_text('\n'.join(lines)+'\n')