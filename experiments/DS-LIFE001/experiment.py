import argparse, copy, hashlib, json, math, os, pickle, random, statistics, subprocess, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from digital_seed.local_mixture import LocalMixture, expert, normalize, update
from digital_seed.lifelong import peak_working_set

HERE = Path(__file__).resolve().parent
PROCESS_START = time.process_time()
RSS_LIMIT = None
DEV = range(951001, 951005)
TEST = range(951100, 951108)
METHODS = ('mixture', 'fixed1', 'flat', 'decay', 'factor', 'gru', 'transformer')
POINTS = (0, 32, 128, 256, 512, 1024)

def world(seed):
    r = random.Random(seed)
    a = list(range(3)) * 3
    r.shuffle(a)
    b = a.copy()
    changed = r.sample(range(9), 3)
    for x in changed:
        b[x] = (a[x] + r.choice((1, 2))) % 3
    c = a.copy()
    for x in r.sample(changed, 2):
        c[x] = b[x]
    for x in r.sample([i for i in range(9) if i not in changed], 3):
        c[x] = (a[x] + r.choice((1, 2))) % 3
    perm = list(range(3))
    r.shuffle(perm)
    cues = []
    for shift in range(3):
        p = [0]*3
        for i in range(3):
            p[perm[i]] = perm[(i+shift)%3]
        cues.append(p)
    r.shuffle(cues)
    assert len(set(a)) == 3 and sum(x != y for x,y in zip(a,b)) == 3
    assert len({tuple(p) for p in cues}) == 3 and all(len(set(p)) == 3 for p in cues)
    return (a,b,c), cues

class Environment:
    def __init__(self,seed,phase,salt):
        self.maps,self.cues=world(seed)
        self.phase=phase
        self.r=random.Random(seed*100003+salt)
        self.cursor=0
    def step(self):
        r=self.r
        x,z=r.randrange(9),r.randrange(3)
        z2=self.cues[self.phase][z]
        if r.random() >= .8: z2=(z2+r.choice((1,2)))%3
        y=self.maps[self.phase][x]
        if r.random() >= .9: y=(y+r.choice((1,2)))%3
        self.cursor+=1
        return (x//3,x%3,z,z2,y)
    def state(self):
        return {'phase':self.phase,'maps':self.maps,'cues':self.cues,
                'rng':self.r.getstate(),'cursor':self.cursor}
    @classmethod
    def restore(cls,s):
        obj=cls.__new__(cls)
        obj.phase,obj.maps,obj.cues,obj.cursor=s['phase'],s['maps'],s['cues'],s['cursor']
        def tup(x): return tuple(tup(v) for v in x) if isinstance(x,list) else x
        obj.r=random.Random()
        obj.r.setstate(tup(s['rng']))
        return obj

def stream(seed,phase,n,salt):
    env=Environment(seed,phase,salt)
    return [env.step() for _ in range(n)]

def obs(e):
    return SimpleNamespace(a=e[0], b=e[1], z1=e[2], z2=e[3])

class Fixed(LocalMixture):
    def feedback(self, y, learn=True):
        x,z1,z2,w,rows = self.pending
        p = normalize([v*row[y] for v,row in zip(w,rows)])
        if learn:
            update(self.components[0], [self.prev,x,z1,z2,y])
            self.updates += 1
        self.belief,self.prev,self.pending = p,x,None

class Counts:
    def __init__(self, name, decay=.995):
        import itertools
        self.name,self.decay,self.rows,self.updates=name,decay,{},0
        self.perms=list(itertools.permutations(range(3)))
        self.mass=[1/6]*6
    def predict(self, o):
        x=3*o.a+o.b
        if self.name!='factor':
            self.last=(x,o.z1,o.z2)
            return normalize(self.rows.get(self.last,[.5]*3))
        w=normalize([v*(.8 if p[o.z1]==o.z2 else .1)
                     for v,p in zip(self.mass,self.perms)])
        rows=[normalize(self.rows.get((k,x),[.5]*3)) for k in range(6)]
        self.pending=(x,w,rows)
        return [sum(v*r[j] for v,r in zip(w,rows)) for j in range(3)]
    def feedback(self,y,learn=True):
        if self.name=='factor':
            x,w,rows=self.pending
            self.mass=normalize([v*r[y] for v,r in zip(w,rows)])
            if learn:
                for k,v in enumerate(self.mass):
                    self.rows.setdefault((k,x),[.5]*3)[y]+=v
        elif learn:
            if self.name=='decay':
                for row in self.rows.values():
                    for j in range(3): row[j]=.5+(row[j]-.5)*self.decay
            self.rows.setdefault(self.last,[.5]*3)[y]+=1
        if learn: self.updates+=1

class Neural:
    def __init__(self, kind, t, seed, width, lr):
        self.t,self.kind,self.n,self.steps = t,kind,0,0
        t.manual_seed(seed)
        nn=t.nn
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed=nn.Linear(7,width)
                if kind=='gru':
                    self.body=nn.GRU(width,width,batch_first=True)
                else:
                    self.pos=nn.Parameter(t.randn(32,width)*.02)
                    self.body=nn.TransformerEncoder(nn.TransformerEncoderLayer(
                        width,4,width*2,dropout=0.,batch_first=True),1,enable_nested_tensor=False)
                self.head=nn.Linear(width,3)
            def forward(self,x):
                z=self.embed(x)
                if kind=='gru': z=self.body(z)[0]
                else:
                    n=z.shape[1]
                    mask=t.triu(t.ones(n,n,dtype=t.bool),diagonal=1)
                    z=self.body(z+self.pos[:n],mask=mask)
                return self.head(z)
        self.net=Net()
        self.opt=t.optim.Adam(self.net.parameters(),lr=lr)
        self.history=[]
    def tensor(self, seq, prev=None):
        rows=[]
        for e in seq:
            rows.append([v/2 for v in e[:4]] + [float(prev==j) for j in range(3)])
            prev=e[4]
        return self.t.tensor([rows],dtype=self.t.float32)
    def probabilities(self, seq):
        with self.t.no_grad():
            return self.net(self.tensor(seq)).softmax(-1)[0].tolist()
    def train(self, seq):
        t=self.t
        self.opt.zero_grad(set_to_none=True)
        loss=t.nn.functional.cross_entropy(self.net(self.tensor(seq))[0],t.tensor([e[4] for e in seq]))
        loss.backward()
        self.opt.step()
        self.steps+=1
        self.n+=len(seq)

def torch_setup():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return torch

def make(name,seed,config,t=None):
    if name=='mixture': return LocalMixture()
    if name=='fixed1': return Fixed()
    if name in ('flat','decay','factor'): return Counts(name,config.get('decay',.995))
    return Neural(name,t,seed,*config[name])

def measure(ps,seq):
    return {'accuracy':sum(max(range(3),key=p.__getitem__)==e[4] for p,e in zip(ps,seq))/len(seq),
            'bits':sum(-math.log2(max(p[e[4]],1e-15)) for p,e in zip(ps,seq))/len(seq)}

def run_chunk(m, seq, learn=True):
    if isinstance(m,Neural):
        ps=m.probabilities(seq)
        if learn: m.train(seq)
        return ps
    ps=[]
    for e in seq:
        ps.append(m.predict(obs(e)))
        m.feedback(e[4],learn=learn)
    return ps

def frozen(m,seed,phase,tag):
    clone=copy.deepcopy(m) if not isinstance(m,Neural) else m
    # Neural inference has no mutable recurrent state or dropout.
    orient=stream(seed,phase,32,800000+tag)
    run_chunk(clone,orient,False)
    probe=stream(seed,phase,64,900000+tag)
    if isinstance(clone,Neural):
        history=orient+probe
        t=clone.t
        with t.no_grad():
            x=t.cat([clone.tensor(history[i-31:i+1]) for i in range(32,96)],dim=0)
            ps=clone.net(x)[:,-1,:].softmax(-1).tolist()
    else:
        ps=run_chunk(clone,probe,False)
    return dict(measure(ps,probe),first=int(max(range(3),key=ps[0].__getitem__)==probe[0][4]))

def size(m):
    if isinstance(m,Neural):
        n=lambda a:a.numel()*a.element_size()
        return {'model_bytes':sum(n(v) for v in m.net.state_dict().values()),
                'optimizer_bytes':sum(n(v) for st in m.opt.state.values() for v in st.values()
                                      if m.t.is_tensor(v)), 'replay_bytes':0}
    state=m.state() if isinstance(m,LocalMixture) else m.__dict__
    return {'model_bytes':len(pickle.dumps(state,protocol=5)),'optimizer_bytes':0,'replay_bytes':0}

def trajectory(name,seed,cfg,t=None, mode='warm', dev=False):
    start_cpu,start_wall=time.process_time(),time.perf_counter()

    m=make(name,seed,cfg,t)
    if mode=='unrelated':
        for phase,n,salt in ((0,1024,11),):
            seq=stream(seed+1000000,phase,n,salt)
            for i in range(0,n,32): run_chunk(m,seq[i:i+32])
    if mode=='equal':
        seq=stream(seed,1,1024,333)
        for i in range(0,1024,32): run_chunk(m,seq[i:i+32])
    blocks=[(0,1024),(1,1024),(0,512),(2,1024)] if mode=='warm' else [(1,1024),(2,1024)]
    out=[]
    for bi,(phase,n) in enumerate(blocks):
        if mode!='warm' and phase==2:
            m=make(name,seed,cfg,t)
            if mode=='equal':
                ss=stream(seed,2,2560,334)
                for j in range(0,2560,32): run_chunk(m,ss[j:j+32])
            if mode=='unrelated':
                for ph,nn,sa in ((0,1024,11),(1,1024,12),(0,512,13)):
                    ss=stream(seed+1000000,ph,nn,sa)
                    for j in range(0,nn,32): run_chunk(m,ss[j:j+32])
        seq=stream(seed,phase,n, 100+(bi if mode=='warm' else (1 if phase==1 else 3)))
        # Target blocks always use the same stream across histories.
        if phase==1: seq=stream(seed,phase,n,101)
        if phase==2: seq=stream(seed,phase,n,103)
        ps=[]
        snaps={}
        costs={}
        for pos in range(0,n+1,32):
            if time.process_time()-PROCESS_START > 290: raise RuntimeError('CPU STOP')
            if RSS_LIMIT is not None and peak_working_set()>RSS_LIMIT: raise RuntimeError('RAM STOP')
            if pos in POINTS and (not dev):
                snaps[str(pos)]={str(k):frozen(m,seed,k,bi*10000+pos*3+k) for k in range(3)}
                costs[str(pos)]={'cpu':time.process_time()-start_cpu,'wall':time.perf_counter()-start_wall,
                                 'size':size(m)}
            if pos<n: ps.extend(run_chunk(m,seq[pos:pos+32]))
        out.append({'phase':phase,'probes':snaps,'costs':costs,'size':size(m),
                    'cpu':time.process_time()-start_cpu,'wall':time.perf_counter()-start_wall,
                    'observations':n,'updates':(m.steps if isinstance(m,Neural) else m.updates),
                    'presentations':n,'pre128':measure(ps[:128],seq[:128]),
                    'prefull':measure(ps,seq)})
    return out

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def continue_run(m,env,n):
    ps=[]
    for _ in range(n):
        e=env.step()
        ps.extend(run_chunk(m,[e]))
    return {'model':m.state(),'environment':env.state(),'predictions':ps}

def restart():
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'synthetic.json'
        m=LocalMixture()
        env=Environment(951001,0,777)
        continue_run(m,env,32)
        payload={'model':m.state(),'environment':env.state()}
        path.write_text(json.dumps(payload),encoding='utf8')
        expected=continue_run(m,env,64)
        raw=subprocess.check_output([sys.executable,'-B',__file__,'--resume',str(path)],text=True)
        actual=json.loads(raw)
        assert digest(expected)==digest(actual)
        assert path.stat().st_size < 64*1024**2
        return {'status':'PASS','bytes':path.stat().st_size,'identity':digest(actual)}

def resume_fixed(path):
    p=json.loads(Path(path).read_text(encoding='utf8'))
    return continue_run(LocalMixture.restore(p['model']),Environment.restore(p['environment']),64)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--resume')
    p.add_argument('--dev',action='store_true')
    p.add_argument('--worker',choices=METHODS)
    p.add_argument('--test',action='store_true')
    args=p.parse_args()
    if args.resume:
        print(json.dumps(resume_fixed(args.resume))); return
    if args.dev:
        t=torch_setup()
        cfg={'decay':.995}
        scores={}
        for name in ('gru','transformer'):
            vals=[]
            for width,lr in ((16,.003),(32,.001)):
                c=dict(cfg); c[name]=(width,lr)
                loss=statistics.mean(trajectory(name,s,c,t,dev=True)[1]['prefull']['bits'] for s in DEV)
                vals.append((loss,width,lr))
            scores[name]=vals
            _,w,lr=min(vals); cfg[name]=[w,lr]
        vals=[]
        for decay in (.98,.995):
            c=dict(cfg,decay=decay)
            vals.append((statistics.mean(trajectory('decay',s,c,dev=True)[1]['prefull']['bits'] for s in DEV),decay))
        scores['decay']=vals
        cfg['decay']=min(vals)[1]
        (HERE/'dev-results.json').write_text(json.dumps(scores,indent=2))
        (HERE/'config.json').write_text(json.dumps(cfg,indent=2))
        return
    if args.worker:
        from lock import verify
        verify()
        global RSS_LIMIT
        name=args.worker
        t=torch_setup() if name in ('gru','transformer') else None
        cfg=json.loads((HERE/'config.json').read_text())
        start=time.process_time()
        base=peak_working_set()
        RSS_LIMIT=base+1024**3
        rows=[]
        for seed in TEST:
            row={'seed':seed}
            for mode in ('warm','fresh','unrelated','equal'):
                row[mode]=trajectory(name,seed,cfg,t,mode)
                if time.process_time()-start>295 or peak_working_set()>base+1024**3:
                    raise RuntimeError('resource STOP')
            rows.append(row)
            (HERE/('raw-'+name+'.json')).write_text(json.dumps({'rows':rows,'cpu':time.process_time()-start,'peak':peak_working_set(),'baseline':base}))
        return
    if args.test:
        from lock import verify
        verify()
        for name in METHODS:
            subprocess.run([sys.executable,'-B',__file__,'--worker',name],check=True,timeout=300)
        return
    p.print_help()

if __name__=='__main__': main()

