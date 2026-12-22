import tkinter as tk,unittest,tempfile
from pathlib import Path
from digital_seed.ring_lab import RingLab
class RingUI(unittest.TestCase):
    def test_real_events_and_controls(self):
        root=tk.Tk()
        try:
            with tempfile.TemporaryDirectory() as td:
                lab=RingLab(root,Path(td));root.update();lab.size.set('3');lab.weight.set('500');lab.delay.set('5');lab.inhibition.set('0');lab.reset();lab.net.run(12,[400,0,0]).run(15,[0,0,0]);lab.draw();self.assertGreater(len(lab.net.events),0);self.assertGreater(len(lab.canvas.find_all()),10);lab.export();self.assertEqual(len(list(Path(td).glob('*.json'))),1);lab.kind.set('Разомкнутое');lab.reset();self.assertEqual(len(lab.net.edges),2);lab.size.set('6');lab.kind.set('Замкнутое');lab.inhibition.set('50');lab.reset();self.assertEqual(len(lab.net.edges),12);lab.close()
        finally:
            try:root.destroy()
            except tk.TclError:pass
