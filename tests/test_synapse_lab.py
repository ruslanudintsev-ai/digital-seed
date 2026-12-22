import tkinter as tk,unittest,tempfile
from pathlib import Path
from digital_seed.synapse_lab import SynapseLab
class SynapseUI(unittest.TestCase):
    def test_view_uses_real_events_and_export(self):
        root=tk.Tk()
        try:
            with tempfile.TemporaryDirectory() as td:
                lab=SynapseLab(root,Path(td));root.update();lab.pulse();lab.pause();lab.net.run(12,[400,0]);lab.draw();self.assertEqual(len(lab.net.spikes[0]),1);self.assertEqual(len(lab.net.pending),1);lab.net.run(10,[0,0]);lab.draw();self.assertEqual(len(lab.net.events),1);self.assertGreater(len(lab.canvas.find_all()),10);lab.science.set(True);lab.toggle_science();self.assertTrue(lab.params.winfo_manager());lab.export();self.assertEqual(len(list(Path(td).glob('*.json'))),1);lab.kind.set('Торможение');lab.reset();self.assertLess(lab.net.edges[0].weight_pa,0)
        finally:root.destroy()
