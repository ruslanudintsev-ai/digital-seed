# MiniGrid readiness adapter

Engineering preparation only. The capability advanced is a reproducible pixel/action boundary for a future isolated learner. The controls check identical seeded traces, hidden-cell occlusion, terminal outcomes and agent continuity across environment resets. No Digital Seed learner is instantiated or trained, and no scientific TEST is registered.

## Setup and run

Run from the repository root in PowerShell. The following uses Python 3.12 and creates a new virtual environment under the OS temporary directory, outside the repository.

```powershell
$venv = Join-Path ([System.IO.Path]::GetTempPath()) ("digital-seed-minigrid-" + [guid]::NewGuid().ToString("N"))
py -3.12 -m venv $venv
$python = Join-Path $venv 'Scripts/python.exe'
& $python -m pip install -r experiments/minigrid_preparation/requirements.txt
& $python -m unittest discover -s experiments/minigrid_preparation -p 'test_*.py' -v
& $python -m experiments.minigrid_preparation.smoke --env empty --seed 7 --steps 12 --episode-limit 4
& $python -m experiments.minigrid_preparation.smoke --env doorkey --seed 7 --steps 12 --episode-limit 4
```

Dependencies are pinned, including the transitive packages used in the verified environment. Installation is confined to the virtual environment. The runner uses no display, GPU, network service, saved game or checkpoint. It performs 1–64 total steps, default 12. The optional episode limit overrides MiniGrid's `max_steps` for a quick reset check. Omit it for upstream defaults. Each new episode uses the next integer seed. The random agent has a separate seeded RNG that continues across episodes.

## Boundary

`MiniGridAdapter("empty" | "doorkey", episode_limit=None)` supports `reset(seed: int) -> ndarray` and `step(action: int) -> Transition`. Reset requires an explicit seed in `0..2**32-1`. The smoke runner additionally validates its seed schedule. `close()` releases the environment. Stepping before reset or after completion raises an error.

The observation is a copied, read-only `uint8` array with shape `(56, 56, 3)` in row/column/RGB order. It is the upstream partial-view RGB raster with 8-pixel tiles. No mission text, symbolic cell indices, direction field, full map, seed or `info` dictionary is passed through the observation. The adapter forces occlusion for both environments, including Empty, whose upstream default allows seeing through walls. Pixels contain the upstream visibility rendering and a fixed view-relative agent marker. This Python interface is a data boundary, not a sandbox against code deliberately accessing private attributes.

Actions are plain integer indices from upstream `Discrete(7)`.

| Index | Upstream action |
|---|---|
| 0 | Turn left |
| 1 | Turn right |
| 2 | Forward |
| 3 | Pickup |
| 4 | Drop |
| 5 | Toggle |
| 6 | Done action (upstream no-op in these environments) |

`Transition` contains `observation`, `reward: float`, `terminated: bool`, `truncated: bool`, and `outcome` (`ongoing`, `success`, `timeout`, or `terminated` for a non-success termination). Its `done` property is the disjunction of the two flags. The reward is the upstream value. A timeout is distinct from reaching the goal. Only the evaluator and adapter handle environment internals.

The smoke CLI prints one JSON object with `environment`, `agent`, `steps`, `episodes_started`, `observation_shape`, `dtype`, `actions`, `outcomes`, and `trace_sha256`. The trace digest covers initial/reset pixels and each action, reward, flags, outcome and resulting pixels. It is a reproducibility check, not a learning metric. The random agent ignores observations and consequences. The runner keeps the supplied agent object across resets.

## Verified smoke evidence

On Windows, Python 3.12.10, MiniGrid 3.0.0 and Gymnasium 1.0.0, all 8 unit/entry-point tests passed. They cover repeated seeded traces in both environments, seed variation, output shape and copying, evaluator-only hidden-cell mutation, success and timeout, invalid inputs and a stateful probe surviving resets. The CLI was also repeated in separate processes.

With seed 7, 12 steps and episode limit 4, both environments started 3 episodes and returned `uint8 (56, 56, 3)`. The observed digests were

| Environment | SHA-256 | Wall time |
|---|---|---|
| Empty | `a4434c7e23dc1ddb9f4fe70f3d6969b1e8ec9f4aaae5281f7b20207eacf2762c` | 0.657 s |
| DoorKey | `8d76fd854723407da84408058475f3f9623eb862a81c26c7e6e3b1860ff2a0d0` | 0.653 s |

Wall times are single local invocations including process startup, not a performance benchmark. The random smoke timed out in each episode. A separate evaluator-only fixed action fixture verifies success in Empty. No energy telemetry was available. No learning, retention or transfer was measured.

## Migration and limits

Catch's `reset`/`step` separation and LIFE003's persistent policy across world transitions motivate this interface. The existing lifelong runtime has its own checkpoint schema and event interface. It is unchanged and is not connected here.

For a future approved experiment, create an isolated learner instance once, pass only the pixel array to its action interface, and deliver the chosen action, reward, next pixels and termination flags through its experience interface. Reset only the environment on `done`. Keep learner state and RNG across episodes, and checkpoint them with the experiment's episode/step position and environment continuation state or an explicit episode-boundary restart. Verify exact continuation on synthetic copies before any private instance is involved. The current event-only lifelong adapter cannot consume these pixels without a separately designed and tested bridge.

Only 5×5 Empty and DoorKey are supported. Fixed layout/start properties can limit generalization. The smoke does not validate a learning algorithm, training budget, task transfer, checkpoint compatibility or mid-episode restoration. No private state or training artifacts are produced. Next step is a separately reviewed bounded protocol if a learner and evaluation design are ready.

## Sources

- [Farama basic usage](https://minigrid.farama.org/content/basic_usage/)
- [Empty](https://minigrid.farama.org/environments/minigrid/EmptyEnv/) and [DoorKey](https://minigrid.farama.org/environments/minigrid/DoorKeyEnv/)
- [RGB partial observation wrapper](https://minigrid.farama.org/api/wrappers/) and [version 3.0.0 implementation](https://github.com/Farama-Foundation/Minigrid/blob/v3.0.0/minigrid/wrappers.py)
- [Catch interface](../DS-CATCH-GAME/game.py), [LIFE003 policy](../DS-LIFE003/learners.py), [LIFE003 session](../DS-LIFE003/run.py), [lifelong persistence](../../digital_seed/lifelong.py)
