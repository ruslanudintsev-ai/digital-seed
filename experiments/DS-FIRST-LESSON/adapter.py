"""Isolated exact-symbol adapter for ExperienceMemory. Synthetic use only."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from digital_seed.experience_memory import ExperienceMemory

LIMIT = 65536
FORMAT = 'synthetic-exact-4x4-v1'


def pack(symbol):
    if type(symbol) not in (list, tuple) or len(symbol) != 4:
        raise ValueError('Expected four binary rows')
    value = 0
    for row in symbol:
        if type(row) not in (list, tuple) or len(row) != 4:
            raise ValueError('Expected four binary columns')
        for bit in row:
            if type(bit) is not int or bit not in (0, 1):
                raise ValueError('Expected integer binary cells')
            value = (value << 1) | bit
    return value


def unpack(value):
    if type(value) is not int or not 0 <= value < LIMIT:
        raise ValueError('Invalid packed symbol')
    return [[(value >> (15 - 4*r - c)) & 1 for c in range(4)] for r in range(4)]


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':')).encode('ascii')


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('Duplicate JSON field')
        obj[key] = value
    return obj


def read_state(data):
    envelope = json.loads(data, object_pairs_hook=unique_object)
    if type(envelope) is not dict or set(envelope) != {'state', 'sha256'}:
        raise ValueError('Invalid envelope')
    state = envelope['state']
    if hashlib.sha256(canonical(state)).hexdigest() != envelope['sha256']:
        raise ValueError('Checksum mismatch')
    return Adapter.restore(state)


class Adapter:
    def __init__(self):
        self.memory = ExperienceMemory()
        self.labels = []
        self.ids = {}

    def decode(self, value):
        return None if value is None else self.labels[value]

    def recall(self, symbol):
        return self.decode(self.memory.recall(pack(symbol)))

    def predict(self, symbol):
        return self.decode(self.memory.predict(pack(symbol)))

    def feedback(self, label):
        if type(label) is not str:
            raise ValueError('Label must be a string')
        if self.memory.pending is None:
            raise ValueError('Prediction required')
        value = self.ids.get(label)
        if value is None:
            if len(self.labels) >= LIMIT:
                raise ValueError('Label capacity exhausted')
            value = len(self.labels)
        self.memory.feedback(value)
        if value == len(self.labels):
            self.labels.append(label)
            self.ids[label] = value

    def state(self):
        return dict(format=FORMAT, version=1, labels=list(self.labels), memory=self.memory.state())

    def serialize(self):
        state = self.state()
        return canonical(dict(state=state, sha256=hashlib.sha256(canonical(state)).hexdigest()))

    @classmethod
    def restore(cls, state):
        if (type(state) is not dict or set(state) != {'format', 'version', 'labels', 'memory'}
                or state['format'] != FORMAT or type(state['version']) is not int
                or state['version'] != 1):
            raise ValueError('Invalid adapter version or framing')
        labels = state['labels']
        if (type(labels) is not list or len(labels) > LIMIT
                or any(type(label) is not str for label in labels) or len(set(labels)) != len(labels)):
            raise ValueError('Invalid label mapping')
        memory = ExperienceMemory.restore(state['memory'])
        if any(key >= LIMIT for key in memory.rows):
            raise ValueError('Invalid symbol key')
        used = {value for counts in memory.rows.values() for value in counts}
        if used != set(range(len(labels))):
            raise ValueError('Inconsistent label mapping')
        obj = cls()
        obj.memory = memory
        obj.labels = list(labels)
        obj.ids = {label: i for i, label in enumerate(labels)}
        return obj
