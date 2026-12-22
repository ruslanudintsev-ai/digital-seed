import tempfile
import tkinter as tk
from pathlib import Path
import unittest
from digital_seed.laboratory import Lab
from digital_seed.lab_session import replay

class LabUITest(unittest.TestCase):
    def test_live_controls_and_export(self):
        root=tk.Tk()
        try:
            root.geometry("1000x700");root.update()
            with tempfile.TemporaryDirectory() as td:
                lab=Lab(root,Path(td)/"lab")
                root.update();self.assertEqual(lab.mode.get(),"Простой");self.assertFalse(lab.advanced.winfo_manager());lab.pulse(1);lab.pause()
                for _ in range(30):lab.step_once()
                self.assertGreater(lab.session.cell.spikes,0)
                self.assertGreater(len(lab.canvas.find_all()),5)
                lab.mode.set("Научный");lab.refresh();root.update()
                self.assertTrue(lab.advanced.winfo_manager())
                self.assertGreater(len(lab.canvas.find_all()),5)
                self.assertFalse(lab.running)
                self.assertEqual(replay(lab.session.snapshot()).samples,lab.session.samples)
                lab.model.current(3);lab.switch()
                self.assertEqual(lab.session.cell.kind,"hh")
                lab.constant();lab.pause();lab.step_once()
                self.assertIn("m",lab.session.samples[-1])
                self.assertIn("I_Na",lab.session.samples[-1])
                lab.vars["gNa"].set("125");lab.apply_params()
                self.assertEqual(lab.session.cell.params["gNa"],125)
                lab.export()
                self.assertEqual(len(list((Path(td)/"lab").glob("explore-*.json"))),2) # previous model autosaved + export
                lab.reset()
                self.assertEqual(lab.session.cell.time,0)
                self.assertEqual(len(list((Path(td)/"lab").glob("explore-*.json"))),3)
        finally:
            root.destroy()
