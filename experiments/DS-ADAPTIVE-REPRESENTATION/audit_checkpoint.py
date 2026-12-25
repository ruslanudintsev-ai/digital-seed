"""Post-run integrity audit on an unrelated synthetic fixture; no pilot replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from model import Life
from run import save_checkpoint, load_checkpoint


def main():
    life = Life(45, methods=("candidate",))
    del life.models["candidate"].x
    with TemporaryDirectory(prefix="ds-audit-") as directory:
        path = Path(directory) / "fixture.ckpt"
        save_checkpoint(path, life, "fixture")
        try:
            restored = load_checkpoint(path, "fixture")
            accepted = not hasattr(restored.models["candidate"], "x")
        except (ValueError, AttributeError):
            accepted = False
    result = {"scope": "post-run synthetic structural audit",
              "case": "missing nested learner.x, valid envelope checksum",
              "incomplete_accepted": accepted,
              "protocol_compliance": "REVISE" if accepted else "PASS",
              "pilot_replayed": False}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
