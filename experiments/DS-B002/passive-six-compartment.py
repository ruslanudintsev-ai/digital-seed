"""Six-state passive reduction with proximal/distal branches.
Preserves physical surface area/volume, fits effective branch coupling to two full-model DC probes.
No biological trace fitting; validation at nonzero frequencies and independent pulses.
"""
import json,sys,hashlib,math
from pathlib import Path
import numpy as np
from neuron import h
h.load_file('stdrun.hoc')
file=Path(sys.argv[1]);h.load_file(str(file));s=h.soma
bas=list(h.basal);api=list(h.apical)
a=h.Section(name='ais_ref');a.L=39.5;a.diam=1.42;a.connect(s(.5))
secs=[s,a]+bas+api
def geom(sec):
    if sec.n3d()<2:return np.pi*sec.diam*sec.L,np.pi*sec.diam**2*sec.L/4
    r=np.array([sec.diam3d(i)/2 for i in range(sec.n3d())])
    p=np.array([[sec.x3d(i),sec.y3d(i),sec.z3d(i)] for i in range(sec.n3d())])
    d=np.linalg.norm(np.diff(p,axis=0),axis=1)
    return float(np.pi*np.sum((r[:-1]+r[1:])*np.sqrt(d*d+np.diff(r)**2))),float(np.pi/3*np.sum(d*(r[:-1]**2+r[:-1]*r[1:]+r[1:]**2)))
def subvol(sec,lo,hi):
    # integrate frusta over normalized arc-length interval, including partial endpoints.
    x=np.array([sec.arc3d(i) for i in range(sec.n3d())]);r=np.array([sec.diam3d(i)/2 for i in range(sec.n3d())])
    total=0.
    for j in range(len(x)-1):
        if x[j+1]<=x[j]:continue
        left=max(lo*sec.L,x[j]);right=min(hi*sec.L,x[j+1])
        if right<=left:continue
        r1,r2=np.interp([left,right],x[j:j+2],r[j:j+2]);total+=np.pi/3*(right-left)*(r1*r1+r1*r2+r2*r2)
    return total
def reduction(cm,seglen,cut):
    for sec in secs:
        sec.Ra=200;sec.cm=cm;sec.insert('pas');sec.g_pas=.0001;sec.e_pas=-70
        sec.nseg=1 if sec in (s,a) else max(1,int(math.ceil(sec.L/seglen))//2*2+1)
    h.finitialize(-70);h.distance(0,.5,sec=s)
    groups=[[s(.5)],[a(.5)]]
    for branch in (bas,api):
        seg=[x for sec in branch for x in sec]
        groups.extend([[x for x in seg if h.distance(x.x,sec=x.sec)<cut],[x for x in seg if h.distance(x.x,sec=x.sec)>=cut]])
    area=np.array([sum(x.area() for x in g) for g in groups])
    vol=[geom(s)[1],geom(a)[1]]+[sum(subvol(x.sec,x.x-.5/x.sec.nseg,x.x+.5/x.sec.nseg) for x in g) for g in groups[2:]]
    assert abs(sum(vol)-sum(geom(sec)[1] for sec in secs))<.1
    assert np.all(area>0)
    g=area*.01*.0001;c=area*.01*cm
    imp=h.Impedance();imp.loc(.5,sec=s);imp.compute(0);zin=imp.input(.5,sec=s)
    roots=[];distal=[]
    for k,branch in enumerate((bas,api)):
        root=[sec for sec in branch if sec.parentseg().sec==s]
        roots.append(sum((1-imp.transfer(.5/sec.nseg,sec=sec)/zin)/sec(.5/sec.nseg).ri() for sec in root))
        gd=groups[3+2*k]
        distal.append(sum(x.area()*imp.transfer(x.x,sec=x.sec)/zin for x in gd)/sum(x.area() for x in gd))
    # Branch DC load and area-weighted distal transfer ratio fix two effective coupling values.
    gc=[1/a(.5).ri()]
    for k,(gin,vd) in enumerate(zip(roots,distal)):
        gp,gd=g[2+2*k:4+2*k]
        vp=(gin-gd*vd)/gp
        assert 0<vd<vp<1,(gin,vd,vp)
        gc.extend([gin/(1-vp),gd*vd/(vp-vd)])
    mat=np.diag(g)
    for i,j,k in [(0,1,gc[0]),(0,2,gc[1]),(2,3,gc[2]),(0,4,gc[3]),(4,5,gc[4])]:
        mat[i,i]+=k;mat[j,j]+=k;mat[i,j]-=k;mat[j,i]-=k
    freq=[]
    for f in (0,1,10,40,100,200,500,1000):
        imp.compute(f);ref=imp.input(.5,sec=s)
        zr=np.linalg.solve(mat+1j*(2*np.pi*f*c*1e-6)*np.eye(6),np.array([1.,0,0,0,0,0]))[0]
        freq.append(dict(hz=f,full_Mohm=ref,reduced_Mohm=float(abs(zr)),relative_error=float((abs(zr)-ref)/ref)))
    assert abs(freq[0]['relative_error'])<1e-6
    eigen,vec=np.linalg.eig(np.diag(1000/c)@mat)
    assert np.all(eigen>0)
    steps=[]
    for dt in (.025,.0125):
        h.dt=dt
        for dur in (1.,500.):
            p=h.IClamp(s(.5));p.delay=20;p.dur=dur;p.amp=.1
            tv=h.Vector().record(h._ref_t);vv=h.Vector().record(s(.5)._ref_v)
            h.finitialize(-70);h.continuerun(20+dur+50)
            t=np.asarray(tv);v=np.asarray(vv)+70
            dc=np.linalg.solve(mat,np.array([.1,0,0,0,0,0]))
            weights=vec[0,:]*np.linalg.solve(vec,dc)
            def step(t):
                t=np.maximum(t,0);return np.real(np.sum(weights[:,None]*(-np.expm1(-eigen[:,None]*t)),axis=0))
            y=step(t-20)-step(t-20-dur)
            steps.append(dict(dt=dt,duration_ms=dur,full_peak_mv=float(v.max()),reduced_peak_mv=float(y.max()),trace_rmse_mv=float(np.sqrt(np.mean((v-y)**2))),max_error_mv=float(np.max(abs(v-y)))))
    return dict(cm=cm,seglen_um=seglen,cut_um=cut,nseg=sum(sec.nseg for sec in secs),area_um2=area.tolist(),volume_um3=vol,axial_uS=gc,branch_dc_uS=roots,distal_dc_transfer=distal,rin_Mohm=zin,freq=freq,steps=steps)
rows=[reduction(cm,seglen,cut) for cm in (.5,1.) for seglen in (20,10) for cut in (50,100,150)]
print(json.dumps(dict(scope='Six passive compartments; physical area/volume from two human reconstructions; effective DC branch coupling using full branch load and distal DC transfer. Distance thresholds 50/100/150um sensitivity only, not fitted to human or high-frequency response. AIS appended reference cylinder.',file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),rows=rows),indent=2,allow_nan=False))
