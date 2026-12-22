"""Explicit feedback and local event journal; no user chat published."""
from pathlib import Path
import hashlib
import json
import os
from .learner import Seed, validate_text

MAX_EVENTS = 10000


def new_state():
    return {"version": 1, "events": []}


def rebuild(state):
    if state.get("version") != 1:
        raise ValueError("unsupported state version")
    learner = Seed()
    pending = None
    for event in state["events"]:
        if event["kind"] == "observation":
            pending = event["text"]
            expected = learner.predict(pending)
            if event["prediction"] != expected.text or event["confidence"] != expected.confidence:
                raise ValueError("journal replay mismatch")
        elif event["kind"] == "feedback":
            if pending is None:
                raise ValueError("feedback without observation")
            learner.learn(pending, event["answer"])
            pending = None
        else:
            raise ValueError("invalid event")
    return learner, pending


def digest(state):
    payload = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def apply(state, *, observation=None, feedback=None):
    if (observation is None) == (feedback is None):
        raise ValueError("choose exactly one action")
    if len(state["events"]) >= MAX_EVENTS:
        raise ValueError("event budget exhausted")
    learner, pending = rebuild(state)
    if observation is not None:
        validate_text(observation)
        p = learner.predict(observation)
        state["events"].append({"kind": "observation", "text": observation,
                                "prediction": p.text, "confidence": p.confidence})
        return {"kind": "prediction", "text": p.text, "confidence": p.confidence,
                "memory_entries": len(learner.memory)}
    if pending is None:
        raise ValueError("no observation awaiting feedback")
    validate_text(feedback)
    learner.learn(pending, feedback)
    state["events"].append({"kind": "feedback", "answer": feedback})
    return {"kind": "feedback_recorded", "memory_entries": len(learner.memory)}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else new_state()


def save(path: Path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(state, stream, ensure_ascii=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
