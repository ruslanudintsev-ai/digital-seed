"""Small from-scratch learners. Inputs are RGB frames and observed transitions."""
import hashlib
import pickle

import numpy as np

ACTIONS = 7
ALPHA, GAMMA = 0.2, 0.95


def encode(frame):
    if not isinstance(frame, np.ndarray) or frame.shape != (56, 56, 3) or frame.dtype != np.uint8:
        raise ValueError("expected 56x56 uint8 RGB")
    # Exact raster identity and generic spatial averaging; no game semantics.
    key = hashlib.sha256(frame.tobytes()).digest()
    features = frame.reshape(7, 8, 7, 8, 3).mean(axis=(1, 3)).astype(np.float32)
    return key, features.reshape(-1) / np.float32(255)


class TableQ:
    def __init__(self):
        self.rows = {}
        self.updates = 0

    def values(self, encoded):
        return self.rows.get(encoded[0], (0.0,) * ACTIONS)

    def update(self, obs, action, reward, nxt, done):
        target = reward if done else reward + GAMMA * max(self.values(nxt))
        row = self.rows.setdefault(obs[0], [0.0] * ACTIONS)
        row[action] += ALPHA * (target - row[action])
        self.updates += 1


class LinearQ:
    def __init__(self):
        self.weights = np.zeros((ACTIONS, 147), dtype=np.float32)
        self.updates = 0

    def values(self, encoded):
        return self.weights @ encoded[1]

    def update(self, obs, action, reward, nxt, done):
        target = reward if done else reward + GAMMA * float(max(self.values(nxt)))
        x = obs[1]
        error = target - float(self.values(obs)[action])
        self.weights[action] += np.float32(ALPHA * error / max(float(x @ x), 1.0)) * x
        self.updates += 1


def greedy(values, rng):
    best = max(values)
    return rng.choice([i for i, value in enumerate(values) if value == best])


def state_bytes(agent, pending=()):
    """Size of a local serialization including the pending replay buffer."""
    return pickle.dumps((agent, pending), protocol=5)


def state_hash(agent, pending=()):
    return hashlib.sha256(state_bytes(agent, pending)).hexdigest()


def replay(agents, pending, update=None):
    """One reverse sweep over the same causal transitions for both learners."""
    for obs, action, reward, nxt, done in reversed(pending):
        for agent in agents:
            if update is None:
                agent.update(obs, action, reward, nxt, done)
            else:
                update(agent, obs, action, reward, nxt, done)
    pending.clear()
