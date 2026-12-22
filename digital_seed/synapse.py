"""Fixed current-based exponential synapses; recurrence is opt-in. Optional plasticity is provided by a subclass."""
from dataclasses import dataclass
from math import exp, expm1, isfinite
import heapq
from .neuron import Cell


@dataclass(frozen=True)
class Edge:
    source: int
    target: int
    weight_pa: float
    delay_ms: float = 5.
    tau_ms: float = 5.


class Network:
    """LIF-only reference; exact event arrival, averaged exponential current per segment.

    Current is held at its integral mean during each segment; membrane coupling
    is a convergent approximation, not exact continuous synaptic integration.
    """
    def __init__(self, n, edges, dt=.05, *, recurrent=False):
        if not 2 <= n <= 16 or not isfinite(dt) or not .001 <= dt <= .1:
            raise ValueError('Network size or step outside research bounds')
        self.edges=tuple(edges); self.dt=dt;self.n=n;self.recurrent=recurrent
        if len(self.edges)>n*(n-1):raise ValueError("too many edges")
        for e in self.edges:
            if not (0<=e.source<n and 0<=e.target<n and e.source!=e.target and (recurrent or e.source<e.target)) or not all(isfinite(x) for x in (e.weight_pa,e.delay_ms,e.tau_ms)) or not -500<=e.weight_pa<=500 or not dt<=e.delay_ms<=100 or not .5<=e.tau_ms<=100:
                raise ValueError('Only bounded synapses with delay >= dt; recurrence must be explicit')
        if len({(e.source,e.target) for e in self.edges})!=len(self.edges):raise ValueError('Duplicate edge')
        self.cells=[Cell('lif',dt=dt) for _ in range(n)]
        self.time=0.;self.currents=[0.]*len(self.edges);self.pending=[];self.events=[];self.spikes=[[] for _ in range(n)]
        self.rows=[self.sample()];self.inputs=[]

    def sample(self):
        return {'t_ms':self.time,'voltage_mv':[c.y[0] for c in self.cells], 'synapse_pa':list(self.currents), 'spike_count':[len(x) for x in self.spikes]}

    def _weight(self, idx):
        return self.edges[idx].weight_pa

    def _transmits(self, idx):
        return self._weight(idx)!=0

    def _pre(self, idx, time):
        pass

    def _posts(self, events):
        pass

    def _deliver(self):
        while self.pending and self.pending[0][0]<=self.time+1e-10:
            arrival,idx,origin=heapq.heappop(self.pending)
            weight=self._weight(idx)
            self.currents[idx]+=weight
            self._pre(idx,arrival)
            self.events.append({'edge':idx,'sent_ms':origin,'arrival_ms':arrival,'delivered_ms':self.time,'current_pa':self.currents[idx]})

    def step(self,external):
        if len(external)!=self.n or any(not isfinite(v) or abs(v)>1000 for v in external):raise ValueError('invalid external drive')
        end=self.time+self.dt;start=self.time;self.inputs.append(list(external));self._deliver()
        while self.time<end-1e-10:
            stop=min(end,self.pending[0][0]) if self.pending else end
            h=stop-self.time
            if h<=1e-10:self._deliver();continue
            drive=list(external)
            for j,e in enumerate(self.edges):
                mean=self.currents[j]*(-expm1(-h/e.tau_ms))*e.tau_ms/h
                drive[e.target]+=mean
            if len(self.pending)>10000 or len(self.events)>1_000_000:raise ArithmeticError("event cap")
            if any(abs(x)>2000 or not isfinite(x) for x in drive):raise ArithmeticError('network drive cap')
            post_events=[]
            for idx,cell in enumerate(self.cells):
                cell.time=self.time
                result=cell.step(drive[idx],min(h,self.dt))
                for t in result['spikes_ms']:
                    self.spikes[idx].append(t)
                    post_events.append((t,idx))
                    for j,e in enumerate(self.edges):
                        if e.source==idx and self._transmits(j):
                            arrival=t+e.delay_ms
                            if arrival<stop-1e-9:raise ArithmeticError('causal scheduler violation')
                            heapq.heappush(self.pending,(arrival,j,t))
            self._posts(sorted(post_events))
            for j,e in enumerate(self.edges):self.currents[j]*=exp(-h/e.tau_ms)
            self.time=stop;self._deliver()
        row=self.sample();self.rows.append(row);return row

    def run(self,duration_ms,external):
        n=round(duration_ms/self.dt)
        if abs(n*self.dt-duration_ms)>1e-8 or not 0<=n<=1_000_000:raise ValueError('duration must align with step')
        for _ in range(n):self.step(external)
        return self

    def snapshot(self):
        from dataclasses import asdict
        return {'n':self.n,'dt_ms':self.dt,'recurrent':self.recurrent,'edges':[asdict(e) for e in self.edges], 'rows':self.rows,'spikes_ms':self.spikes,'events':self.events,'pending':self.pending,'external_pa':self.inputs}
