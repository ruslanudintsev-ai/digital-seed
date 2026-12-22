"""Local JSON interface; observation and feedback are separate actions."""
import argparse
import json
import sys
from pathlib import Path
from .session import apply, digest, load, rebuild, save

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, default=Path(".seed-state/session.json"))
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    state = load(args.state)
    if args.initialize:
        if args.state.exists():
            raise SystemExit("session already exists; not reset")
        save(args.state, state)
    if args.status or args.initialize:
        seed, pending = rebuild(state)
        result = {"events": len(state["events"]), "memory_entries": len(seed.memory),
                  "awaiting_feedback": pending is not None, "state_hash": digest(state)}
    else:
        # No interpreting text as commands; the harness chooses the typed channel.
        request = json.load(sys.stdin)
        if not isinstance(request, dict) or set(request) not in ({"observation"}, {"feedback"}):
            raise SystemExit("invalid action")
        result = apply(state, **request)
        save(args.state, state)
        result["state_hash"] = digest(state)
    print(json.dumps(result, ensure_ascii=False))

if __name__ == "__main__":
    main()
