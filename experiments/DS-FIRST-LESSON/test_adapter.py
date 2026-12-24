import copy
import hashlib
import json
import unittest

from adapter import Adapter, LIMIT, canonical, pack, read_state, unpack


class AdapterTests(unittest.TestCase):
    def test_reversible_row_major(self):
        for key in (0, 1, 0x8000, 0x8421, 0xffff, 0x1357):
            self.assertEqual(pack(unpack(key)), key)
        self.assertEqual(unpack(0x8000)[0], [1, 0, 0, 0])
        self.assertEqual(unpack(1)[3], [0, 0, 0, 1])

    def test_invalid_inputs(self):
        for symbol in (None, [], [[0]*4]*3, [[0]*3]*4, [[True]*4]*4,
                       [[2]*4]*4, '0000', [[0.0]*4]*4):
            with self.assertRaises(ValueError):
                pack(symbol)
        for key in (-1, LIMIT, True, 0.0):
            with self.assertRaises(ValueError):
                unpack(key)

    def test_feedback_framing_and_read_only(self):
        a = Adapter()
        key = unpack(7)
        with self.assertRaises(ValueError):
            a.feedback('x')
        self.assertIsNone(a.predict(key))
        with self.assertRaises(ValueError):
            a.predict(unpack(8))
        with self.assertRaises(ValueError):
            a.serialize()
        with self.assertRaises(ValueError):
            a.feedback(None)
        a.feedback('')
        with self.assertRaises(ValueError):
            a.feedback('again')
        before = a.serialize()
        self.assertEqual(a.recall(key), '')
        self.assertIsNone(a.recall(unpack(6)))
        self.assertEqual(a.serialize(), before)
        self.assertEqual(read_state(before).serialize(), before)

    def test_dynamic_labels_and_ties(self):
        a = Adapter()
        key = unpack(19)
        for label in ('ёж\x00', 'arbitrary 🟢'):
            a.predict(key)
            a.feedback(label)
        self.assertIsNone(a.recall(key))
        a.predict(key)
        a.feedback('ёж\x00')
        self.assertEqual(a.recall(key), 'ёж\x00')
        self.assertEqual(a.labels, ['ёж\x00', 'arbitrary 🟢'])

    def test_corrupt_and_duplicate_state(self):
        a = Adapter()
        a.predict(unpack(3))
        a.feedback('label')
        original = a.state()
        for mutate in (lambda s: s.update(version=2), lambda s: s.update(version=True),
                       lambda s: s.update(format='unknown'), lambda s: s.update(extra=1),
                       lambda s: s.update(labels=['label', 'label']),
                       lambda s: s.update(labels=['other', 'unused']),
                       lambda s: s['memory'].update(version=2),
                       lambda s: s['memory'].update(events=99),
                       lambda s: s['memory']['rows'].append(copy.deepcopy(s['memory']['rows'][0])),
                       lambda s: s['memory']['rows'][0][1].append([0, 1]),
                       lambda s: s['memory']['rows'][0][1].__setitem__(0, [1, 1]),
                       lambda s: s['memory']['rows'][0].__setitem__(0, LIMIT)):
            state = copy.deepcopy(original)
            mutate(state)
            envelope = dict(state=state, sha256=hashlib.sha256(canonical(state)).hexdigest())
            with self.assertRaises(ValueError):
                read_state(canonical(envelope))
        envelope = json.loads(a.serialize())
        envelope['sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            read_state(canonical(envelope))
        with self.assertRaises(ValueError):
            read_state(b'{"state":{},"state":{},"sha256":""}')

    def test_capacity_refuses_without_learning(self):
        a = Adapter()
        a.labels = [str(i) for i in range(LIMIT)]
        a.ids = {label: i for i, label in enumerate(a.labels)}
        a.predict(unpack(1))
        with self.assertRaises(ValueError):
            a.feedback('new')
        self.assertEqual(a.memory.events, 0)
        self.assertEqual(a.memory.pending, 1)


if __name__ == '__main__':
    unittest.main()
