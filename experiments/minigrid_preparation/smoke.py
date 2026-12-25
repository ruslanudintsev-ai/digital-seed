"""Bounded headless smoke observer using a random, nonlearning agent."""
import argparse
import hashlib
import json
import random

from .adapter import ACTION_COUNT, ENV_IDS, MiniGridAdapter


class RandomNonlearningAgent:
    """Uniform actions independent of pixels and rewards. No learned state."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def act(self, observation) -> int:
        return self.rng.randrange(ACTION_COUNT)


def run_smoke(env, agent, seed: int, steps: int) -> dict:
    """Reset episodes independently of the supplied agent; keep it alive."""
    if type(steps) is not int or not 1 <= steps <= 64:
        raise ValueError("steps must be an integer in 1..64")
    # Validate the whole seed schedule before starting the environment.
    if type(seed) is not int or not 0 <= seed <= 2**32 - steps:
        raise ValueError("seed leaves insufficient room for episode seeds")
    episode = 0
    observation = env.reset(seed)
    digest = hashlib.sha256(observation.tobytes())
    actions, outcomes = [], []
    for index in range(steps):
        action = agent.act(observation)
        transition = env.step(action)
        actions.append(action)
        outcomes.append(transition.outcome)
        digest.update(json.dumps([action, transition.reward, transition.terminated,
                                  transition.truncated, transition.outcome],
                                 separators=(",", ":")).encode("ascii"))
        digest.update(transition.observation.tobytes())
        observation = transition.observation
        if transition.done and index + 1 < steps:
            episode += 1
            observation = env.reset(seed + episode)
            digest.update(observation.tobytes())
    return {"agent": "random-nonlearning", "steps": steps, "episodes_started": episode + 1,
            "observation_shape": list(observation.shape), "dtype": str(observation.dtype),
            "actions": actions, "outcomes": outcomes, "trace_sha256": digest.hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=ENV_IDS, default="empty")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--episode-limit", type=int, default=None,
                        help="Optional MiniGrid max_steps override, 1..1000")
    args = parser.parse_args()
    env = None
    try:
        env = MiniGridAdapter(args.env, args.episode_limit)
        result = run_smoke(env, RandomNonlearningAgent(args.seed), args.seed, args.steps)
        print(json.dumps({"environment": args.env, **result}, sort_keys=True))
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
