# Calibration, excluded from hold-out analysis.
from digital_seed.generalization import *
for mode in MODES:
    r=trial(12345,mode)
    print(mode,'rate',r['stages'][-1]['metrics'],flush=True)
for mode in ('fixed','competition','homeostasis','meta','adapted'):
    r=trial(12345,mode,True,.1)
    print(mode,'LIF',r['stages'][-1]['metrics'],flush=True)
