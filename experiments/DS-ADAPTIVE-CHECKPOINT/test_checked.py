"""New synthetic fixtures only. Never invoke the registered pilot runner."""
import base64
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from checked import END, MAX_BYTES, Life, METHODS, configuration, decode, dumps, encode, load_checkpoint, pack, save_checkpoint
from model import digest

LOCK = "synthetic-checkpoint-v2"


def trace(life):
    result = []
    for _ in range(64):
        phase, predictions, y, branch, _, _ = life.step()
        result.append([phase, predictions, y, branch, digest(life)])
    return result


def envelope(payload, life):
    s = dumps(payload)
    return dumps({"version": 2, "lock": LOCK, "config": configuration(life),
                  "sha256": hashlib.sha256(s.encode()).hexdigest(),
                  "payload": s}).encode()


class CheckedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.life = Life(918273, diagnostics=True, methods=METHODS)
        for _ in range(3100):
            cls.life.step()

    def test_corrupt_nested_valid_checksum(self):
        def corrupt(change):
            state = pack(self.life)
            change(state["fields"])
            with self.assertRaises(ValueError):
                decode(envelope(state, self.life), LOCK)

        def learner(f):
            return f["models"]["candidate"]["fields"]

        def missing_x(f):
            del learner(f)["x"]

        def wrong_shape(f):
            learner(f)["x"]["shape"] = [32, 32]

        def nan_array(f):
            import struct
            a = learner(f)["sx"]
            raw = base64.b64decode(a["data"])
            a["data"] = base64.b64encode(struct.pack("<d", float("nan")) + raw[8:]).decode()

        def wrong_moment(f):
            learner(f)["sy"] = 999

        def bad_rng(f):
            learner(f)["rng"]["state"]["state"]["inc"] = 2

        def missing_stream_rng(f):
            del f["stream"]["fields"]["nrng"]

        def missing_fresh(f):
            del f["fresh"]["candidate"]

        for change in (missing_x, wrong_shape, nan_array, wrong_moment, bad_rng, missing_stream_rng,
                       missing_fresh, lambda f: learner(f).__setitem__("n", True),
                       lambda f: f["models"].pop("raw"),
                       lambda f: learner(f).__setitem__("pairs", 0),
                       lambda f: learner(f).__setitem__("temporal", False),
                       lambda f: f["stream"]["fields"].__setitem__("frames", 0),
                       lambda f: learner(f)["window"].__setitem__("data", "!"),
                       lambda f: learner(f).__setitem__("unexpected", 1)):
            with self.subTest(change=change.__name__):
                corrupt(change)

    def test_envelope_rejection(self):
        data = encode(self.life, LOCK)
        env = json.loads(data)
        for changes in ({"version": 1}, {"version": True}, {"sha256": "0"*64},
                        {"lock": "wrong"}, {"payload": "{}"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                decode(dumps({**env, **changes}).encode(), LOCK)
        for bad in (b"not json", b'{"version":2,"version":2}', b"\x80\x05pickle"):
            with self.assertRaises(ValueError):
                decode(bad, LOCK)

    def test_independent_hostile_fixtures(self):
        original = json.loads(encode(self.life, LOCK))

        def extreme_block(fields):
            block = fields["stream"]["fields"]["blocks"][0]
            block["data"] = base64.b64encode(__import__("struct").pack("<d", 1e308)).decode()

        mutations = (
            lambda f: f["stream"]["fields"].__setitem__("s", 1e308),
            lambda f: f["equal_rng"]["fields"].__setitem__("s", -1e308),
            extreme_block,
            lambda f: f["models"]["full"]["fields"].__setitem__("labels", True),
            lambda f: f["stream"]["fields"].__setitem__("nrng", {"$": "unknown"}),
            lambda f: f["models"]["full"]["fields"].__setitem__("rng", {"$": "rng", "state": {}}),
        )
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                env = original.copy()
                payload = json.loads(env["payload"])
                mutate(payload["fields"])
                env["payload"] = json.dumps(payload)
                env["sha256"] = hashlib.sha256(env["payload"].encode()).hexdigest()
                with self.assertRaises(ValueError):
                    decode(json.dumps(env).encode(), LOCK)
        with self.assertRaises(ValueError):
            decode(b" " * (MAX_BYTES + 1), LOCK)

    def test_refresh_and_cache_corruption(self):
        life = Life(918275, methods=("candidate",))
        for _ in range(16):
            life.step()
        state = pack(life)
        state["fields"]["models"]["candidate"]["fields"]["basis"] = pack(life.models["candidate"].basis * 2)
        with self.assertRaises(ValueError):
            decode(envelope(state, life), LOCK)
        state = pack(self.life)
        model = state["fields"]["models"]["candidate"]["fields"]
        del model["bias"]
        with self.assertRaises(ValueError):
            decode(envelope(state, self.life), LOCK)
        cached = copy.deepcopy(self.life)
        m = cached.models["candidate"]
        m.predict(m.x[0])
        state = pack(cached)
        state["fields"]["models"]["candidate"]["fields"]["weight"] = pack(m.weight * 0)
        with self.assertRaises(ValueError):
            decode(envelope(state, cached), LOCK)

    def test_atomic_and_fresh_process_continuation(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fixture.ckpt"
            save_checkpoint(path, self.life, LOCK)
            original = path.read_bytes()
            with patch("checked.os.replace", side_effect=OSError("simulated failure")):
                with self.assertRaises(OSError):
                    save_checkpoint(path, self.life, LOCK)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(td).iterdir()), [path])
            restored = load_checkpoint(path, LOCK)
            self.assertEqual(digest(restored), digest(self.life))
            expected = trace(copy.deepcopy(self.life))
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--resume", str(path)],
                                  check=True, capture_output=True, text=True, timeout=60)
            self.assertEqual(json.loads(proc.stdout), json.loads(json.dumps(expected)))

    def test_positions_and_methods(self):
        for method in METHODS:
            life = Life(918274, methods=(method,))
            for pos in (0, 16, 513, 514):
                while life.pos < pos:
                    life.step()
                self.assertEqual(digest(decode(encode(life, LOCK), LOCK)), digest(life))

    def test_diagnostic_boundaries(self):
        life = copy.deepcopy(self.life)
        for pos in (3584, 4608, END):
            while life.pos < pos:
                life.step()
            self.assertEqual(digest(decode(encode(life, LOCK), LOCK)), digest(life))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--resume":
        print(json.dumps(trace(load_checkpoint(sys.argv[2], LOCK))))
    else:
        unittest.main()
