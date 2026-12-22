from digital_seed.self_organization import *
for m in MODES:
 r=trial(12345,m)
 print(m,[(s['label'],s['metrics']['correct'],s['metrics']['old_correct'],s['metrics']['active_fraction']) for s in r['stages']])
for m in MODES:
 r=trial(12345,m,True,.1)
 print('SPIKE',m,[(s['label'],s['metrics']['correct'],s['metrics']['old_correct'],s['metrics']['active_fraction']) for s in r['stages']],flush=True)
