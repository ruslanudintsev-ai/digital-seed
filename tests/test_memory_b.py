import unittest,tempfile
from pathlib import Path
from digital_seed.memory_b import *
from digital_seed import official_e005 as runner

class MemoryBTests(unittest.TestCase):
    def test_inhibition_fixed_and_probe(self):
        net=build_b(SEEDS_B[0],'hebb',.1)
        p,_=design_b(SEEDS_B[0])
        before=weights(net)
        exposure_b(net,p['A'])
        self.assertEqual(weights(net)[30:],before[30:])
        self.assertNotEqual(weights(net)[:30],before[:30])
        prior=weights(net)
        probe=probe_b(net,p['A'][:2])
        self.assertEqual(weights(net),prior)
        self.assertEqual(len(probe.spikes),7)
    def test_runner_export(self):
        old={a:getattr(runner,a) for a in ('N','CYCLES','design','build','exposure','frozen_probe','score')}
        try:
            for k,v in dict(N=7,CYCLES=1,design=design_b,build=build_b,exposure=exposure_b,frozen_probe=probe_b,score=score_b).items():setattr(runner,k,v)
            with tempfile.TemporaryDirectory() as p:
                r=runner.condition(SEEDS_B[0],'fixed',.1,Path(p))
                self.assertEqual(r['status'],'OK')
                self.assertEqual(len(r['checkpoints']),5)
        finally:
            for k,v in old.items():setattr(runner,k,v)
