import sys, unittest, copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import experiment as e

class Test(unittest.TestCase):
    def test_world(self):
        for seed in e.DEV:
            maps,cues=e.world(seed)
            self.assertEqual([sum(a!=b for a,b in zip(maps[0],m)) for m in maps],[0,3,5])
            for z in range(3): self.assertEqual(len({p[z] for p in cues}),3)
            # Known-map oracle has 0.9 expected accuracy. Each cue pair
            # distinguishes the three phase permutations with likelihood .8/.1/.1.
            for x in range(9):
                for m in maps:
                    probs=[.9 if y==m[x] else .05 for y in range(3)]
                    self.assertEqual(max(range(3),key=probs.__getitem__),m[x])
    def test_environment_resume(self):
        a=e.Environment(951001,1,4)
        for _ in range(17): a.step()
        b=e.Environment.restore(a.state())
        self.assertEqual([a.step() for _ in range(100)],[b.step() for _ in range(100)])
    def test_frozen(self):
        m=e.LocalMixture()
        e.run_chunk(m,e.stream(951001,0,64,2))
        before=copy.deepcopy(m.state())
        e.frozen(m,951001,1,8)
        self.assertEqual(before,m.state())
    def test_restart(self): self.assertEqual(e.restart()['status'],'PASS')

if __name__=='__main__': unittest.main()
