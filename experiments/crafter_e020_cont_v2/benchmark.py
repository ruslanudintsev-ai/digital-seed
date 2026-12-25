"""One bounded engineering-only memory run. No registered scientific seeds."""
import json
from pathlib import Path
import tempfile

from .runner import SECONDS
from .monitor import monitor
from experiments.crafter_e020.runtime import await_supervisor, process_usage
from experiments.crafter_e020.session import Session
from experiments.crafter_e020.test_fixtures import engineering_factory
from experiments.crafter_e020.state import atomic_write, read_snapshot


def benchmark_worker(output, channel, parent_pid):
    await_supervisor(channel, parent_pid)
    from experiments.crafter_e020.runner import low_priority
    low_priority()
    session = Session(0, "eligibility", engineering_factory)
    samples = [{"steps": 0, "peak_bytes": process_usage()[1]}]
    for step in range(1, 5001):
        session.step()
        if step % 1000 == 0:
            samples.append({"steps": step, "peak_bytes": process_usage()[1]})
    atomic_write(output, samples)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "samples.json"
        result = monitor(benchmark_worker, (output,), SECONDS)
        if result["reason"] == "ok":
            result["worker_samples"] = read_snapshot(output)
        result["seed"] = 900000001
        result["energy"] = "NOT_MEASURED"
        print(json.dumps(result, sort_keys=True))
        return 0 if result["reason"] == "ok" else 75


if __name__ == "__main__":
    raise SystemExit(main())
