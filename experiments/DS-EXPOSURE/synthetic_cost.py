"""Synthetic cost check, separate from test worlds and test results."""
import time
import run
s=run.Stream(70002)
m=run.b.Learner("temporal")
for _ in range(100):
    pair,_=s.next()
    m.observe_pair(*pair)
for group in s.labels[:2]:
    for rows in group:
        for pair,y in rows: m.observe_pair(*pair,y)
def measure(fn):
    c=time.process_time(); w=time.perf_counter()
    for _ in range(100): fn()
    return dict(repetitions=100,cpu_seconds=time.process_time()-c,wall_seconds=time.perf_counter()-w)
state=m.state()
result=dict(seed=70002,probe_64=measure(lambda:run.score(m,s.probes[2])),
            restore=measure(lambda:run.b.Learner.restore(state)),
            serialize=measure(lambda:run.canonical(m.state())),
            restart=run.restart_test(),peak_rss=run.b.peak_working_set())
run.dump(run.HERE/"synthetic-cost.json",result)
