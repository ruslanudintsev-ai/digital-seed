import tkinter as tk,tempfile,unittest
from pathlib import Path
from digital_seed.organization_lab import OrganizationLab
class OrganizationLabTests(unittest.TestCase):
    def test_train_and_probe(self):
        root=tk.Tk();root.withdraw()
        with tempfile.TemporaryDirectory() as p:
            lab=OrganizationLab(root,Path(p));root.update()
            lab.begin(1);lab.pause();self.assertEqual(lab.index,1)
            before=lab.net.state();lab.probe(0);self.assertEqual(before,lab.net.state())
            self.assertEqual(lab.actual.n,14);lab.export();self.assertTrue(list(Path(p).glob('*.json')))
            lab.close()
