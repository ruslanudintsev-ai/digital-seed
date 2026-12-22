"""No model, dictionary, or semantic rules. This is a retrieval baseline."""
from collections import Counter, deque
from dataclasses import dataclass

MAX_BYTES = 512
MAX_MEMORY = 1024


def validate_text(value: str) -> bytes:
    if not isinstance(value, str):
        raise ValueError("text must be a string")
    b = value.encode("utf-8")
    if not b or len(b) > MAX_BYTES:
        raise ValueError("text length outside the permitted range")
    return b


@dataclass(frozen=True)
class Prediction:
    text: str | None
    confidence: float | None


class Seed:
    def __init__(self):
        self.memory: deque[tuple[bytes, bytes]] = deque(maxlen=MAX_MEMORY)

    def predict(self, observation: str) -> Prediction:
        key = validate_text(observation)
        counts = Counter(answer for seen, answer in self.memory if seen == key)
        if not counts:
            return Prediction(None, None)
        # Deterministic tie-breaking; no language-specific ordering.
        best = min(counts, key=lambda a: (-counts[a], a))
        return Prediction(best.decode("utf-8"), counts[best] / counts.total())

    def learn(self, observation: str, demonstrated_answer: str) -> None:
        self.memory.append((validate_text(observation), validate_text(demonstrated_answer)))
