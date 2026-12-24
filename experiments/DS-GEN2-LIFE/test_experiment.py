import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment as e


class DiagnosticTests(unittest.TestCase):
    def test_context_is_independent_of_tables(self):
        a, b = e.Tables(True), e.Tables(False)
        b.local[0][0] = [1000., 0., 0.]
        ta, tb = [], []
        a.trace, b.trace = ta.append, tb.append
        for event in e.life.stream(955001, 0, 256, 888):
            e.observe(a, event, True)
            e.observe(b, event, True)
            self.assertEqual(ta[-1], tb[-1])
        self.assertEqual(len(ta), 256)

    def test_frozen_parameters(self):
        for name in e.METHODS:
            m = e.make(name)
            events = e.life.stream(955002, 0, 64, 889)
            for event in events[:32]:
                e.observe(m, event, True)
            clone = copy.deepcopy(m)
            before = copy.deepcopy(clone)
            for event in events[32:]:
                e.observe(clone, event, False)
            if isinstance(m, e.Tables):
                self.assertEqual(before.local, clone.local)
                self.assertEqual(before.base, clone.base)
                self.assertEqual(before.context.counts, clone.context.counts)
            elif isinstance(m, e.LocalMixture):
                self.assertEqual(before.components, clone.components)
            else:
                self.assertEqual(before.rows, clone.rows)

    def test_matched_inputs_and_independent_maps(self):
        ws = e.worlds()
        seq, other, ci = e.streams(e.CFG["dev_seeds"][0], ws[e.CFG["dev_seeds"][0]])
        self.assertEqual([x[:4] for x in seq[3]], [x[:4] for x in ci])
        for x, y in zip(seq, other):
            self.assertEqual([v[:4] for v in x], [v[:4] for v in y])
        self.assertNotEqual(ws[e.CFG["dev_seeds"][0]][1][2], ws[e.CFG["dev_seeds"][0]][2])

    def test_static_filter_and_cost(self):
        m = e.Tables(True)
        b = m.context.b[:]
        e.run_seq(m, e.life.stream(955003, 0, 32, 890), e.Meter(300), False, "probe", True)
        self.assertEqual(b, m.context.b)
        self.assertEqual(m.updates, 0)


if __name__ == "__main__":
    unittest.main()
