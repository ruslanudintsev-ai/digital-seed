"""Experimental synthetic experience memory with exact and masked access."""
from uuid import UUID, uuid4

from .lifelong import atomic_write, digest, encode, read_json

WIDTH = 64
ALL = (1 << WIDTH) - 1


def checked(value, maximum):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError("Invalid code")
    return value


class ExperienceMemory:
    """One set of observed key/outcome counts, with derived search indexes.

    A masked query supplies only visible bits. Compatible keys must be unique;
    partial cues need at least two visible active bits. Queries never learn.
    """
    def __init__(self):
        self.id = str(uuid4())
        self.events = 0
        self.rows = {}
        self.keys = []
        self.ones = [0] * WIDTH
        self.pending = None

    def recall(self, visible, mask=ALL):
        checked(visible, ALL)
        checked(mask, ALL)
        if visible & ~mask:
            raise ValueError("Hidden bits must be zero")
        if mask == ALL:
            key = visible if visible in self.rows else None
        else:
            if visible.bit_count() < 2:
                return None
            matches = (1 << len(self.keys)) - 1
            remaining = mask
            while remaining and matches:
                bit = remaining & -remaining
                column = self.ones[bit.bit_length() - 1]
                matches &= column if visible & bit else ~column
                remaining ^= bit
            if not matches or matches & (matches - 1):
                return None
            key = self.keys[matches.bit_length() - 1]
        if key is None:
            return None
        counts = self.rows[key]
        best = max(counts.values())
        winners = [value for value, count in counts.items() if count == best]
        return winners[0] if len(winners) == 1 else None

    def predict(self, key):
        if self.pending is not None:
            raise ValueError("Feedback required")
        result = self.recall(key)
        self.pending = key
        return result

    def feedback(self, value):
        checked(value, 65535)
        if self.pending is None:
            raise ValueError("Prediction required")
        key = self.pending
        if key not in self.rows:
            index = len(self.keys)
            self.keys.append(key)
            self.rows[key] = {}
            for i in range(WIDTH):
                if key & (1 << i):
                    self.ones[i] |= 1 << index
        counts = self.rows[key]
        counts[value] = counts.get(value, 0) + 1
        self.events += 1
        self.pending = None

    def state(self):
        if self.pending is not None:
            raise ValueError("Checkpoint requires a feedback boundary")
        return dict(version=1, id=self.id, events=self.events,
                    rows=[[k, sorted(self.rows[k].items())] for k in self.keys])

    @classmethod
    def restore(cls, state):
        if (type(state) is not dict or set(state) != {'version', 'id', 'events', 'rows'}
                or type(state['version']) is not int or state['version'] != 1
                or type(state['id']) is not str or str(UUID(state['id'])) != state['id']
                or UUID(state['id']).version != 4 or type(state['rows']) is not list):
            raise ValueError("Invalid memory state")
        obj = cls()
        obj.id = state['id']
        expected = checked(state['events'], 2**63 - 1)
        # Rebuild indexes from the same stored experience counts.
        for entry in state['rows']:
            if type(entry) is not list or len(entry) != 2:
                raise ValueError("Invalid memory row")
            key, pairs = entry
            checked(key, ALL)
            if key in obj.rows or type(pairs) is not list or not pairs:
                raise ValueError("Invalid memory row")
            index = len(obj.keys)
            obj.keys.append(key)
            obj.rows[key] = {}
            for pair in pairs:
                if type(pair) is not list or len(pair) != 2:
                    raise ValueError("Invalid outcome count")
                value, count = pair
                checked(value, 65535)
                if type(count) is not int or count <= 0 or value in obj.rows[key]:
                    raise ValueError("Invalid outcome count")
                obj.rows[key][value] = count
                obj.events += count
            for i in range(WIDTH):
                if key & (1 << i):
                    obj.ones[i] |= 1 << index
        if obj.events != expected:
            raise ValueError("Inconsistent event count")
        return obj

    def save(self, path):
        state = self.state()
        atomic_write(path, encode(dict(state=state, sha256=digest(state))))

    @classmethod
    def load(cls, path):
        envelope = read_json(path)
        if set(envelope) != {'state', 'sha256'} or digest(envelope['state']) != envelope['sha256']:
            raise ValueError("Memory checksum mismatch")
        return cls.restore(envelope['state'])
