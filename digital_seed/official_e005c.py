"""Independent held-out validation of incoming-weight budget."""
from . import official_e005 as runner
from .memory_c import *
def main():
    runner.SEEDS=SEEDS_C
    runner.DT=DT_C
    runner.MODES=('hebb','fixed')  # fixed comparator sufficient; sequential already measured in B
    runner.CYCLES=CYCLES_B
    runner.N=7
    runner.design=design_b
    runner.build=build_c
    runner.exposure=exposure_c
    runner.frozen_probe=probe_b
    runner.score=score_b
    runner.EXPERIMENT='DS-E005-C'
    runner.main()
if __name__=='__main__':main()
