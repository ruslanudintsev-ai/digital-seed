"""Locked plasticity experiments using actual LIF events and frozen probes."""
import json,hashlib,itertools,subprocess,time,platform
from pathlib import Path
import numpy as np
from .synapse import Edge,Network
from .plasticity import PlasticNetwork
ROOT=Path(__file__).resolve().parents[1]

def probe(weight,dt):
    n=Network(2,[Edge(0,1,weight,5,20)],dt).run(12,[400,0]).run(88,[0,0]);return n

def train_cycle(net,order):
    first=[400,0] if order=='causal' else [0,400];second=first[::-1]
    net.run(12,first).run(8,[0,0]).run(12,second).run(168,[0,0]);return net

def run():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    o=ROOT/'.official-runs'/('DS-E004-'+sha[:12]);o.mkdir(parents=True,exist_ok=False);tr=o/'traces';tr.mkdir();rows=[];groups=[];t0=time.perf_counter()
    def save(net,name):
        x=net.rows;t=np.array([q['t_ms'] for q in x]);np.savez_compressed(tr/(name+'.npz'),t_ms=t,voltage_mv=np.array([q['voltage_mv'] for q in x]),synapse_pa=np.array([q['synapse_pa'] for q in x]),weight_pa=np.array([q.get('weight_pa',[net.edges[0].weight_pa]) for q in x]),external_pa=np.array(net.inputs[:len(t)-1]),attempted_external_pa=np.array(net.inputs[len(t)-1:]))
    for mode,soft,order in itertools.product(('stdp','hebb','fixed'),(True,False),('causal','anti')):
        pair=[]
        for dt in (.05,.025):
            name=f'{mode}-{int(soft)}-{order}-{dt}';net=PlasticNetwork(2,[Edge(0,1,250,5,20)],dt,rule=mode,soft=soft);before=probe(250,dt);save(before,name+'-before');err=None;w_train=None;silent=None
            try:
                for _ in range(20):train_cycle(net,order)
                w_train=net.rules[0].w;counts=list(map(len,net.spikes));net.run(1000,[0,0]);silent=counts==list(map(len,net.spikes))
            except (ValueError,ArithmeticError,OverflowError) as e:err=str(e)
            w=net.rules[0].w;after=probe(w,dt);save(net,name+'-train');save(after,name+'-after');m={'name':name,'mode':mode,'soft':soft,'order':order,'dt':dt,'status':'OK' if err is None else 'STOPPED','error':err,'w_train':w_train,'w_final':w,'silence':silent,'bounds':all(0<=q['after']<=500 for q in net.rules[0].log),'updates':net.rules[0].log,'train_spikes_ms':net.spikes,'deliveries':net.events,'before_spikes_ms':before.spikes[1],'after_spikes_ms':after.spikes[1],'before_peak_mv':max(q['voltage_mv'][1] for q in before.rows),'after_peak_mv':max(q['voltage_mv'][1] for q in after.rows)};rows.append(m);pair.append(m)
        a,b=pair;ok=a['status']==b['status']=='OK' and abs(a['w_final']-b['w_final'])<=1 and len(a['after_spikes_ms'])==len(b['after_spikes_ms']) and all(abs(x-y)<=.2 for x,y in zip(a['after_spikes_ms'],b['after_spikes_ms']));groups.append({'mode':mode,'soft':soft,'order':order,'converged':ok,'fine':b['name']})
    nominal=[x for x in rows if x['soft']];valid=all(g['converged'] for g in groups if g['soft'])
    h1=valid and all(x['w_final']>=300 if x['mode']=='hebb' or x['mode']=='stdp' and x['order']=='causal' else x['w_final']<=200 if x['mode']=='stdp' else x['w_final']==250 for x in nominal)
    h2=valid and all(not x['before_spikes_ms'] and (bool(x['after_spikes_ms']) if x['mode']=='stdp' and x['order']=='causal' else not x['after_spikes_ms'] and (x['before_peak_mv']-x['after_peak_mv']>=1 if x['mode']=='stdp' else True)) for x in nominal if x['mode'] in ('stdp','fixed'))
    h3=all(x['silence'] and x['w_train'] is not None and abs(x['w_train']-x['w_final'])<=1e-8 and x['bounds'] for x in rows)
    result={'commit':sha,'protocol_sha256':hashlib.sha256((ROOT/'experiments/DS-E004-PROTOCOL.md').read_bytes()).hexdigest(),'python':platform.python_version(),'numpy':np.__version__,'wall_s':time.perf_counter()-t0,'h1':h1,'h2':h2,'h3':h3,'converged':sum(g['converged'] for g in groups),'groups':groups,'runs':rows,'stops':sum(x['status']!='OK' for x in rows),'energy':'NOT MEASURED'}
    (o/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8');(o/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  traces/{p.name}\n' for p in sorted(tr.glob('*.npz'))),encoding='utf8');print(o,{k:result[k] for k in ('h1','h2','h3','converged','stops','wall_s')},flush=True)
if __name__=='__main__':run()
