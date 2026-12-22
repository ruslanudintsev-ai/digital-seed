import tkinter as tk,unittest,tempfile
from pathlib import Path
from digital_seed.plastic_lab import PlasticLab
class PlasticUI(unittest.TestCase):
    def test_actual_weight_and_frozen_probe(self):
        root=tk.Tk()
        try:
            with tempfile.TemporaryDirectory() as td:
                lab=PlasticLab(root,Path(td));root.update();lab.one();self.assertNotEqual(lab.weights[-1],250);w=lab.net.rules[0].w;lab.test();self.assertEqual(w,lab.net.rules[0].w);self.assertEqual(len(lab.probes),2);self.assertGreater(len(lab.canvas.find_all()),10);lab.export();self.assertEqual(len(list(Path(td).glob('*.json'))),1);lab.close()
        finally:
            try:root.destroy()
            except tk.TclError:pass
