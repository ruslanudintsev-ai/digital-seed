"""Model-only timing on synthetic RGB; never opens a scientific environment."""
import json
import time

import numpy as np

from experiments.minigrid_eligibility_v2.runtime import process_usage
from .model import Transformer


def main():
    model = Transformer(123)
    image = np.random.default_rng(12).integers(0, 256, (56, 56, 3), dtype=np.uint8)
    wall, cpu = time.monotonic(), time.process_time()
    for _ in range(100):
        actions = [model.sample(model.probabilities(image)) for _ in range(24)]
        model.update([image]*24, actions, 0.5)
    print(json.dumps({"synthetic_actions": 2400, "parameters": model.parameters,
                      "wall_seconds": time.monotonic()-wall,
                      "cpu_seconds": time.process_time()-cpu,
                      "peak_process_rss_bytes": process_usage()[1],
                      "energy": "NOT_MEASURED"}))


if __name__ == "__main__":
    main()
