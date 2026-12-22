import tempfile
from pathlib import Path
import tkinter as tk
import unittest
from digital_seed.desktop import Chat
from digital_seed.session import load, digest


class DesktopTest(unittest.TestCase):
    def test_public_buttons_and_persisted_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            root = tk.Tk()
            root.withdraw()
            try:
                chat = Chat(root, path)
                chat.entry.insert(0, "test-a")
                chat.submit(False)
                self.assertIn("[нет ответа]", chat.history.get("1.0", "end"))
                self.assertEqual(str(chat.approve["state"]), "disabled")
                chat.entry.insert(0, "test-b")
                chat.submit(True)
                chat.entry.insert(0, "test-a")
                chat.submit(False)
                self.assertIn("Digital Seed: test-b", chat.history.get("1.0", "end"))
                self.assertEqual(str(chat.approve["state"]), "normal")
                chat.confirm()
                self.assertEqual(len(load(path)["events"]), 4)
                self.assertEqual(digest(load(path)), digest(chat.state))
            finally:
                root.destroy()
