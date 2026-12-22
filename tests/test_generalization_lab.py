import tkinter as tk,tempfile,unittest
from pathlib import Path
from digital_seed.generalization_lab import GeneralizationLab
class GeneralizationLabTests(unittest.TestCase):
    def test_invariant_probe_frozen(self):
        root=tk.Tk();root.withdraw()
        with tempfile.TemporaryDirectory() as p:
            lab=GeneralizationLab(root,Path(p));root.update();lab.begin(1);lab.pause()
            self.assertEqual(lab.index,1);before=lab.net.state()
            lab.probe();self.assertEqual(before,lab.net.state());self.assertEqual(lab.actual.n,14)
            lab.export();self.assertTrue(list(Path(p).glob('*.json')));lab.close()
