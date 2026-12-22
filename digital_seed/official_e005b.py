"""Separate locked follow-up; reuse the primary measurement functions."""
from . import official_e005 as runner
from .memory_b import *

def main():
    runner.SEEDS=SEEDS_B
    runner.MODES=MODES_B
    runner.CYCLES=CYCLES_B
    runner.N=7
    runner.design=design_b
    runner.build=build_b
    runner.exposure=exposure_b
    runner.frozen_probe=probe_b
    runner.score=score_b
    runner.EXPERIMENT='DS-E005-B'
    runner.main()
if __name__=='__main__':main()
