"""Synthetic interaction and restart checks for the local UI."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from digital_seed.learning_ui import DemoSession, DemoStore, EmptyAdapter, make_server, stimulus

ROOT = Path(__file__).resolve().parents[1]


class LearningUITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "synthetic"

    def test_pixels_and_empty_adapter(self):
        red = stimulus("red", "circle")
        blue = stimulus("blue", "circle")
        square = stimulus("red", "square")
        mask = lambda p: [[v != [245, 247, 250] for v in row] for row in p["rgb"]]
        self.assertEqual(mask(red), mask(blue))
        self.assertNotEqual(mask(red), mask(square))
        self.assertNotEqual(red, blue)
        self.assertEqual((red["width"], red["height"]), (9, 9))
        session = DemoSession()
        self.assertIsInstance(session.adapter, EmptyAdapter)
        with self.assertRaises(ValueError):
            session.action("respond", None)
        session.action("observe", {"color": "red", "shape": "circle"})
        session.action("respond", None)
        session.action("feedback", "круг")
        self.assertIsNone(session.view()["response"])
        self.assertEqual(session.view()["count"], 3)
        session.action("observe", {"color": "blue", "shape": "square"})
        self.assertIsNone(session.view()["response"])
        self.assertEqual(DemoSession.restore(session.snapshot()).view(), session.view())
        broken = json.loads(json.dumps(session.snapshot()))
        broken["events"][0]["stimulus"]["rgb"][0][0] = [1, 2, 3]
        with self.assertRaises(ValueError):
            DemoSession.restore(broken)

    def test_http_actions_security_and_reload(self):
        store = DemoStore(self.path)
        server = make_server(0, store)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"

        def get(path):
            with urlopen(base + path, timeout=5) as r:
                return r.read()

        def post(kind, data=None, origin=base):
            req = Request(base + "/api/action", json.dumps({"kind": kind, "data": data}).encode(),
                          {"Content-Type": "application/json", "Origin": origin}, method="POST")
            with urlopen(req, timeout=5) as r:
                return json.load(r)

        self.assertIn("Первые наблюдения", get("/").decode())
        self.assertEqual(json.loads(get("/api/stimulus?color=green&shape=triangle")),
                         stimulus("green", "triangle"))
        with self.assertRaises(HTTPError) as err:
            get("/digital_seed/lifelong.py")
        self.assertEqual(err.exception.code, 404)
        with self.assertRaises(HTTPError) as err:
            post("save", origin="http://example.com")
        self.assertEqual(err.exception.code, 403)
        with self.assertRaises(HTTPError):
            post("observe", {"color": "invalid", "shape": "circle"})
        post("observe", {"color": "green", "shape": "triangle"})
        post("respond")
        post("feedback", "зелёный")
        saved = post("save")
        post("observe", {"color": "red", "shape": "square"})
        self.assertEqual(post("reload"), saved)
        self.assertEqual(store.load().view(), saved)

    def test_process_restart(self):
        def start():
            proc = subprocess.Popen([sys.executable, "-m", "digital_seed.learning_ui",
                                     "--state", str(self.path), "--port", "0"],
                                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, encoding="utf-8",
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            try:
                line = proc.stdout.readline()
                if not line:
                    _, error = proc.communicate(timeout=5)
                    self.fail(error)
                return proc, line.strip().split()[-1].rstrip("/")
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                proc.communicate(timeout=5)
                raise

        def stop(proc):
            proc.terminate()
            proc.communicate(timeout=5)

        proc, base = start()
        try:
            for kind, data in (("observe", {"color": "blue", "shape": "square"}), ("respond", None), ("save", None)):
                req = Request(base + "/api/action", json.dumps({"kind": kind, "data": data}).encode(),
                              {"Content-Type": "application/json", "Origin": base}, method="POST")
                with urlopen(req, timeout=5) as r:
                    saved = json.load(r)
        finally:
            stop(proc)
        proc, base = start()
        try:
            with urlopen(base + "/api/state", timeout=5) as r:
                self.assertEqual(json.load(r), saved)
        finally:
            stop(proc)

    def test_refuses_git_paths(self):
        with self.assertRaises(ValueError):
            DemoStore(ROOT / "demo-state-forbidden")

    def test_corrupt_save_is_not_reset(self):
        store = DemoStore(self.path)
        session = DemoSession()
        session.action("observe", {"color": "red", "shape": "circle"})
        store.save(session)
        value = json.loads(store.path.read_text(encoding="utf-8"))
        value["demo"]["events"].clear()
        store.path.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            store.load()
        self.assertTrue(store.path.exists())


if __name__ == "__main__":
    unittest.main()
