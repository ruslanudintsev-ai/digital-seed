"""Synthetic engineering controls for local state. No private instance is used."""
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from digital_seed.lifelong import (
    Instance, anchor_location, control_events, digest, encode, load, local_path,
    measured, read_json, recover, save, secure_directory,
)

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts" / "check_private_artifacts.py"


class LifelongTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "primary"

    def cli(self, path, *args, ok=True):
        p = subprocess.run([sys.executable, "-m", "digital_seed.lifelong", "--state", str(path), *args],
                           capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(p.returncode == 0, ok, p.stderr)
        return json.loads(p.stdout) if ok else p.stderr

    def test_entrypoint_restart_and_fork(self):
        born = self.cli(self.path, "birth", "--seed", "42")
        self.assertEqual(born["weight"], 0)
        first = self.cli(self.path, "run", "A", "B")
        child_path = self.root / "child"
        child = self.cli(self.path, "fork", "--to", str(child_path))
        self.assertNotEqual(child["id"], born["id"])
        self.assertEqual(child["parent"]["id"], born["id"])
        resumed = self.cli(self.path, "run", "A")
        self.assertEqual(self.cli(child_path, "status")["experience"], 2)
        copied = self.cli(child_path, "run", "A")
        self.assertEqual(encode(load(self.path).learner.state()), encode(load(child_path).learner.state()))
        self.assertEqual(resumed["weight"], copied["weight"])
        self.assertEqual(resumed["id"], born["id"])
        self.assertEqual(resumed["experience"], 3)
        m = first["measurements"]
        self.assertEqual((m["observations"], m["actions"], m["rule_events"]), (2, 2, 4))
        self.assertGreater(m["weight_updates"], 0)
        self.assertGreater(first["checkpoint_bytes"], 0)
        for phase in ("load", "advance", "save"):
            for key in ("cpu_seconds", "wall_seconds", "peak_python_bytes"):
                self.assertGreaterEqual(m[phase][key], 0)
            self.assertIsNone(m[phase]["joules"])
        self.cli(child_path, "run", "B")
        self.assertEqual(load(self.path).experience, 3)

    def test_uninterrupted_matches_restarted(self):
        direct = Instance(123)
        split = Instance(123)
        for c in "ABABA":
            direct.step(c, control_events(c))
        for c in "AB":
            split.step(c, control_events(c))
        save(split, self.path)
        split = load(self.path)
        for c in "ABA":
            split.step(c, control_events(c))
        self.assertEqual(encode(direct.learner.state()), encode(split.learner.state()))
        self.assertEqual(direct.experience, split.experience)

    def test_semantic_validation_with_recomputed_checksum(self):
        obj = Instance(1)
        obj.step("A", control_events("A"))
        save(obj, self.path)
        target = self.path / "checkpoint.json"
        original = json.loads(target.read_text(encoding="utf-8"))
        mutations = [
            lambda s: s.update(id="bad UUID"),
            lambda s: s.update(actions=0),
            lambda s: s.update(schema=True),
            lambda s: s.update(parent={"id": s["id"], "revision": 1, "sha256": "0"*64}),
            lambda s: s.update(environment=None),
            lambda s: s["learner"]["rule"].update(w="30"),
            lambda s: s["learner"]["rule"].update(w=501),
            lambda s: s["learner"]["rule"].update(time=999),
            lambda s: s["learner"]["rule"].update(pre=[-1]),
            lambda s: s["learner"]["rule"]["log"][0].update(raw_delta=5),
            lambda s: s["learner"].update(clock=999),
            lambda s: s["learner"].update(rng=[3, [0], None]),
            lambda s: s["learner"].update(seed=2),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                data = copy.deepcopy(original)
                mutate(data["state"])
                data["sha256"] = digest(data["state"])
                target.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises((ValueError, TypeError, OverflowError)):
                    load(self.path)
        for value in (float("nan"), float("inf"), -float("inf")):
            data = copy.deepcopy(original)
            data["state"]["learner"]["rule"]["w"] = value
            target.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load(self.path)
        target.write_text('{"state": {}, "state": {}, "sha256": ""}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load(self.path)

    def test_copy_and_rollback_require_explicit_fork_or_recovery(self):
        obj = Instance(2)
        save(obj, self.path)
        target = self.path / "checkpoint.json"
        old = target.read_bytes()
        copied = self.root / "copied"
        secure_directory(copied, create=True)
        shutil.copyfile(target, copied / "checkpoint.json")
        with self.assertRaises((OSError, ValueError)):
            load(copied)
        with self.assertRaises(ValueError):
            save(Instance(0), copied)
        obj.step("A", control_events("A"))
        save(obj, self.path)
        target.write_bytes(old)
        with self.assertRaisesRegex(ValueError, "anchor"):
            load(self.path)
        restored = recover(self.path)
        self.assertEqual(restored.revision, 3)
        self.assertEqual(restored.experience, 0)
        self.assertEqual(restored.recovery["replaced_revision"], 2)
        self.assertEqual(load(self.path).committed_digest, restored.committed_digest)
        with self.assertRaises(ValueError):
            recover(self.path)

    def test_replaced_directory_identity_is_rejected(self):
        save(Instance(7), self.path)
        moved = self.root / "moved"
        self.path.rename(moved)
        secure_directory(self.path, create=True)
        shutil.copyfile(moved / "checkpoint.json", self.path / "checkpoint.json")
        with self.assertRaisesRegex(ValueError, "identity"):
            load(self.path)

    def test_interrupted_replace_and_anchor_write(self):
        obj = Instance(1)
        save(obj, self.path)
        previous = (self.path / "checkpoint.json").read_bytes()
        obj.step("A", control_events("A"))
        real_replace = os.replace
        def fail_target(src, dst):
            if Path(dst).name == "checkpoint.json":
                raise PermissionError("Windows sharing violation")
            return real_replace(src, dst)
        with patch("digital_seed.lifelong.os.replace", side_effect=fail_target):
            with self.assertRaises(PermissionError):
                save(obj, self.path)
        self.assertEqual((self.path / "checkpoint.json").read_bytes(), previous)
        self.assertEqual(load(self.path).experience, 0)
        self.assertFalse(list(self.path.glob(".pending-*")))
        def fail_anchor(src, dst):
            if Path(dst).parent.name == ".digital-seed-anchors":
                raise PermissionError("anchor blocked")
            return real_replace(src, dst)
        with patch("digital_seed.lifelong.os.replace", side_effect=fail_anchor):
            with self.assertRaises(PermissionError):
                save(obj, self.path)
        with self.assertRaisesRegex(ValueError, "anchor"):
            load(self.path)
        self.assertEqual(recover(self.path).revision, 1)
        self.assertEqual(load(self.path).experience, 0)

    def test_corrupt_current_and_stale_writer(self):
        obj = Instance(1)
        save(obj, self.path)
        stale = load(self.path)
        obj.step("B", control_events("B"))
        save(obj, self.path)
        with self.assertRaises(ValueError):
            save(stale, self.path)
        self.cli(self.path, "birth", ok=False)
        (self.path / "checkpoint.json").write_bytes(b"{")
        self.cli(self.path, "status", ok=False)
        self.cli(self.path, "recover")
        self.assertEqual(load(self.path).revision, 3)

    def test_invalid_events_do_not_advance(self):
        obj = Instance(0)
        before = encode(obj.state())
        with self.assertRaises(ValueError):
            obj.step("A", ["pre", "invalid"])
        self.assertEqual(encode(obj.state()), before)

    def test_birth_refuses_existing_files_without_changes(self):
        secure_directory(self.path, create=True)
        (self.path / ".gitignore").write_bytes(b"foreign rules\n")
        (self.path / "notes.txt").write_bytes(b"keep me")
        before = {p.name: p.read_bytes() for p in self.path.iterdir()}
        self.cli(self.path, "birth", ok=False)
        self.assertEqual({p.name: p.read_bytes() for p in self.path.iterdir()}, before)
        self.assertFalse((self.root / ".digital-seed-anchors").exists())

    def test_bounded_checkpoint_read_and_memory(self):
        save(Instance(42), self.path)
        checkpoint = self.path / "checkpoint.json"
        self.assertLess(checkpoint.stat().st_size, 16 * 1024)
        data, metrics = measured(lambda: read_json(checkpoint))
        self.assertIn("state", data)
        self.assertLess(metrics["peak_python_bytes"], 2 * 1024 * 1024, metrics)

        class Reader(io.BytesIO):
            def read(self, size=-1):
                self.assert_size(size)
                return super().read(size)

            def assert_size(self, size):
                if not 0 < size <= 16:
                    raise AssertionError(f"Unbounded read: {size}")

        class Source:
            def __init__(self, data):
                self.data = data

            def open(self, mode):
                return Reader(self.data)

        with patch("digital_seed.lifelong.safe_file"), \
             patch("digital_seed.lifelong.MAX_BYTES", 32), \
             patch("digital_seed.lifelong.READ_BLOCK_BYTES", 16):
            self.assertEqual(read_json(Source(b"{}" + b" " * 30)), {})
            with self.assertRaisesRegex(ValueError, "size limit"):
                read_json(Source(b"{}" + b" " * 31))

    def test_path_and_acl_boundaries(self):
        (self.root / ".git").mkdir()
        with self.assertRaisesRegex(ValueError, "Git"):
            save(Instance(0), self.path)
        (self.root / ".git").rmdir()
        bare = self.root / "bare"
        subprocess.run(["git", "init", "--bare", "--template=", str(bare)], check=True, capture_output=True)
        with self.assertRaisesRegex(ValueError, "Git"):
            local_path(bare / "state")
        save(Instance(0), self.path)
        if os.name == "nt":
            with patch("digital_seed.lifelong.windows_acl", side_effect=ValueError("ACL denied")):
                with self.assertRaisesRegex(ValueError, "ACL"):
                    load(self.path)
        else:
            self.path.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "permissions"):
                load(self.path)
            self.path.chmod(0o700)
        link = self.root / "alias"
        try:
            link.symlink_to(self.path, target_is_directory=True)
        except OSError:
            return  # Windows may lack symlink privilege.
        with self.assertRaisesRegex(ValueError, "Reparse"):
            local_path(link / "child")

    @unittest.skipUnless(os.name == "nt", "Windows ownership control")
    def test_new_windows_objects_get_user_owner_existing_objects_are_only_checked(self):
        from digital_seed import lifelong
        with patch.object(lifelong, "windows_set_new_owner", wraps=lifelong.windows_set_new_owner) as owner:
            save(Instance(42), self.path)
            self.assertGreaterEqual(owner.call_count, 5)
            owner.reset_mock()
            load(self.path)
            owner.assert_not_called()
        with patch.object(lifelong, "windows_sid", return_value="S-1-5-18"), \
             patch.object(lifelong, "windows_set_new_owner") as owner:
            with self.assertRaisesRegex(ValueError, "owned by current user"):
                secure_directory(self.path, create=True)
            owner.assert_not_called()

    def test_git_staged_and_ci_checks_on_synthetic_repo(self):
        repo = self.root / "repo"
        env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        subprocess.run(["git", "init", "--template=", str(repo)], env=env, check=True, capture_output=True)
        def git(*args):
            return subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)
        def check(mode):
            return subprocess.run([sys.executable, str(CHECK), mode], cwd=repo, env=env, capture_output=True)
        (repo / ".gitignore").write_text("checkpoint.json\nexperience.jsonl\n", encoding="utf-8")
        (repo / "checkpoint.json").write_text("synthetic", encoding="utf-8")
        (repo / "experience.jsonl").write_text("synthetic", encoding="utf-8")
        git("add", ".")
        self.assertEqual(check("--staged").returncode, 0)
        git("add", "-f", "checkpoint.json", "experience.jsonl")
        self.assertEqual(check("--staged").returncode, 1)
        self.assertEqual(check("--tracked").returncode, 1)

    def test_private_dump_and_journal_patterns(self):
        repo = self.root / "patterns"
        env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        subprocess.run(["git", "init", "--template=", str(repo)], env=env, check=True, capture_output=True)

        def git(*args):
            return subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True)

        def check(mode):
            return subprocess.run([sys.executable, str(CHECK), mode], cwd=repo, env=env, capture_output=True)

        shutil.copyfile(ROOT / ".gitignore", repo / ".gitignore")
        (repo / "notes.txt").write_text("synthetic", encoding="utf-8")
        self.assertEqual(git("add", ".gitignore", "notes.txt").returncode, 0)
        names = ("session.dump", "memory.dmp", "experience.log", "ARCHIVE.DUMP",
                 "memory-001.log", "session.log", "checkpoint.log", "other.dmp")
        for name in names:
            (repo / name).write_text("synthetic", encoding="utf-8")
            self.assertEqual(git("check-ignore", "--no-index", name).returncode, 0, name)
        self.assertEqual(check("--staged").returncode, 0)
        self.assertEqual(check("--tracked").returncode, 0)
        self.assertEqual(git("add", "-f", "--", *names).returncode, 0)
        for mode in ("--staged", "--tracked"):
            result = check(mode)
            self.assertEqual(result.returncode, 1)
            for name in names:
                self.assertIn(name.encode(), result.stderr)


if __name__ == "__main__":
    unittest.main()
