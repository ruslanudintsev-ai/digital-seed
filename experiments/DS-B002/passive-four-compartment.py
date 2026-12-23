"""Passive 4-compartment reduction against original reconstructed human dendrites.
Preserve physical lateral area and frustum volume separately; no active-channel fit.
Run in NEURON Python with one author HOC path per process.
"""
import json,sys,hashlib,math
from pathlib import Path
import numpy as np
from neuron import h
h.load_file('stdrun.hoc')
file=Path(sys.argv[1]);h.load_file(str(file))
s=h.soma
bas=list(h.basal);api=list(h.apical)
a=h.Section(name='ais_ref');a.L=39.5;a.diam=1.42;a.connect(s(.5))
sections=[s,a]+bas+api
def geom(sec):
    if sec.n3d()<2:
        return np.pi*sec.diam*sec.L,np.pi*sec.diam**2*sec.L/4
    r=np.array([sec.diam3d(i)/2 for i in range(sec.n3d())])
    p=np.array([[sec.x3d(i),sec.y3d(i),sec.z3d(i)] for i in range(sec.n3d())])
    d=np.linalg.norm(np.diff(p,axis=0),axis=1)
    return float(np.pi*np.sum((r[:-1]+r[1:])*np.sqrt(d*d+np.diff(r)**2))),float(np.pi/3*np.sum(d*(r[:-1]**2+r[:-1]*r[1:]+r[1:]**2)))
groups=[[s],[a],bas,api]
geometry=[dict(area_um2=sum(geom(i)[0] for i in g),volume_um3=sum(geom(i)[1] for i in g),sections=len(g)) for g in groups]
def full(cm,seglen):
    for sec in sections:
        sec.Ra=200;sec.cm=cm;sec.insert('pas');sec.g_pas=.0001;sec.e_pas=-70
        sec.nseg=1 if sec in (s,a) else max(1,int(math.ceil(sec.L/seglen))//2*2+1)
    h.finitialize(-70)
    imp=h.Impedance();imp.loc(.5,sec=s);imp.compute(0)
    zin=imp.input(.5,sec=s)
    # Branch DC conductance from transfer ratio at first segment and connection resistance.
    # All root branches join soma midpoint in these reference morphologies.
    roots=[]
    for branch in (bas,api):
        root=[sec for sec in branch if sec.parentseg().sec==s]
        assert root and all(abs(sec.parentseg().x-.5)<1e-10 for sec in root)
        roots.append(sum((1-imp.transfer(.5/sec.nseg,sec=sec)/zin)/sec(.5/sec.nseg).ri() for sec in root))
    area=[sum(sum(seg.area() for seg in sec) for sec in group) for group in groups]
    g=np.array(area)*.01*.0001
    c=np.array(area)*.01*cm
    # For each dendritic compartment: DC series branch load equals the full branch input.
    # Physical capacitance retained, coupling is effective, not geometrical.
    gc=[1/a(.5).ri()]
    for gin,gm in zip(roots,g[2:]):
        assert 0<gin<gm
        gc.append(gin*gm/(gm-gin))
    mat=np.diag(g)
    for i,k in enumerate(gc,1):
        mat[0,0]+=k;mat[i,i]+=k;mat[0,i]-=k;mat[i,0]-=k
    freq=[]
    for f in (0,1,10,40,100,200):
        imp.compute(f)
        reference=imp.input(.5,sec=s)
        rhs=np.array([1.,0,0,0])
        zr=np.linalg.solve(mat+1j*(2*np.pi*f*c*1e-6)*np.eye(4),rhs)[0]
        freq.append(dict(hz=f,full_Mohm=reference,reduced_Mohm=float(abs(zr)),relative_error=float((abs(zr)-reference)/reference),phase_rad=float(np.angle(zr))))
    # Passive eigenmodes: real negative time constants positive, ms conversion.
    lam=np.linalg.eigvals(np.diag(1000/c)@mat)
    assert np.all(lam>0) and abs(freq[0]['relative_error'])<1e-6
    # Independent time-domain check: no adjustment beyond simulated DC load.
    steps=[]
    h.dt=.025
    A=np.diag(1000/c)@mat
    eigen,vec=np.linalg.eig(A)
    for dur in (1.,500.):
        pulse=h.IClamp(s(.5));pulse.delay=20;pulse.dur=dur;pulse.amp=.1
        tv=h.Vector().record(h._ref_t);vv=h.Vector().record(s(.5)._ref_v)
        h.finitialize(-70);h.continuerun(20+dur+50)
        t=np.asarray(tv);v=np.asarray(vv)+70
        dc=np.linalg.solve(mat,np.array([.1,0,0,0]))
        weights=vec[0,:]*(np.linalg.solve(vec,dc))
        def step(t):
            t=np.maximum(t,0)
            return np.real(np.sum(weights[:,None]*(-np.expm1(-eigen[:,None]*t)),axis=0))
        y=step(t-20)-step(t-20-dur)
        steps.append(dict(duration_ms=dur,full_peak_mv=float(v.max()),reduced_peak_mv=float(y.max()),trace_rmse_mv=float(np.sqrt(np.mean((v-y)**2))),max_error_mv=float(np.max(abs(v-y)))))
    return dict(steps=steps,cm=cm,seglen_um=seglen,nseg=sum(sec.nseg for sec in sections),area_um2=area,c_pF=c.tolist(),branch_dc_uS=roots,axial_uS=gc,rin_Mohm=zin,reduced_tau_ms=sorted((1/lam).tolist()),freq=freq)
rows=[full(cm,seglen) for cm in (.5,1.) for seglen in (20,10)]
print(json.dumps(dict(scope='Passive anatomical 4-compartment DC reduction; two dendritic loads and physical soma/AIS. All passive Rm=10000, Ra=200, uniform Cm sensitivity; no physiological fitting; DC calibrated to simulated full morphology only. AIS appended as separate reference cylinder.',file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),geometry=geometry,rows=rows),indent=2,allow_nan=False))

