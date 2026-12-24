import json
from pathlib import Path
import tempfile
import unittest

from digital_seed.experience_memory import ALL, ExperienceMemory
from digital_seed.lifelong import secure_directory


class MemoryTests(unittest.TestCase):
    def teach(self, memory, key, value):
        prediction = memory.predict(key)
        memory.feedback(value)
        return prediction

    def test_one_memory_exact_mask_and_rejection(self):
        m = ExperienceMemory()
        self.assertIsNone(self.teach(m, 0b1111, 42))
        self.teach(m, 0b10111, 9)
        self.assertEqual(m.recall(0b1111), 42)
        self.assertEqual(m.recall(0b1001, 0b11001), 42)
        self.assertIsNone(m.recall(0b111, 0b111))
        self.assertIsNone(m.recall(0, 0))
        self.assertIsNone(m.recall(0b110000))
        with self.assertRaises(ValueError):
            m.recall(2, 1)
        with self.assertRaises(ValueError):
            m.recall(True)

    def test_conflict_and_causal_boundary(self):
        m = ExperienceMemory()
        self.teach(m, 7, 0)
        self.assertEqual(m.predict(7), 0)
        with self.assertRaises(ValueError):
            m.predict(8)
        with self.assertRaises(ValueError):
            m.state()
        m.feedback(1)
        self.assertIsNone(m.recall(7))
        self.teach(m, 7, 1)
        self.assertEqual(m.recall(7), 1)
        with self.assertRaises(ValueError):
            m.feedback(0)

    def test_checkpoint_continuation_and_corruption(self):
        m = ExperienceMemory()
        for key in (15, 23, 39):
            self.teach(m, key, key + 1)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'state'
            secure_directory(directory, create=True)
            path = directory / 'synthetic.json'
            m.save(path)
            restored = ExperienceMemory.load(path)
            self.assertEqual(m.state(), restored.state())
            for key in (15, 71, 23):
                self.assertEqual(self.teach(m, key, key + 1),
                                 self.teach(restored, key, key + 1))
            self.assertEqual(m.state(), restored.state())
            envelope = json.loads(path.read_text())
            envelope['state']['events'] += 1
            path.write_text(json.dumps(envelope))
            with self.assertRaises(ValueError):
                ExperienceMemory.load(path)

    def test_restore_validates_counts_and_index(self):
        m = ExperienceMemory()
        self.teach(m, ALL, 65535)
        state = json.loads(json.dumps(m.state()))
        restored = ExperienceMemory.restore(state)
        self.assertEqual(restored.recall(3, 3), 65535)
        state['events'] = 0
        with self.assertRaises(ValueError):
            ExperienceMemory.restore(state)

    def test_index_matches_linear_scan(self):
        import random
        rng = random.Random(91699)
        m = ExperienceMemory()
        keys = [rng.getrandbits(64) for _ in range(20)]
        for i, key in enumerate(keys):
            self.teach(m, key, i)
        before = m.state()
        for _ in range(100):
            mask = rng.getrandbits(64)
            value = rng.choice(keys) & mask
            hits = [i for i, k in enumerate(keys) if k & mask == value]
            expected = hits[0] if len(hits) == 1 and value.bit_count() >= 2 else None
            self.assertEqual(m.recall(value, mask), expected)
        self.assertEqual(before, m.state())


if __name__ == '__main__':
    unittest.main()
