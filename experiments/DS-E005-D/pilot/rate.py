from digital_seed.retention import *
for seed in (12345,12346,12347):
 for m in MODES:
  r=trial(seed,m)
  a=r['steps'][2]['metrics'];b=r['steps'][-1]['metrics']
  print(seed,m,'three',sum(x[0] for x in a),sum(x[1] for x in a),'six',sum(x[0] for x in b),sum(x[1] for x in b),'replay',len(r['replays']))
