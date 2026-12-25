"""One transition across the existing pixel adapter boundary."""


def advance(environment, policy, image):
    """The caller owns resets. Never pass environment metadata to the policy."""
    action = policy.act(image)
    transition = environment.step(action)
    policy.observe(action, transition.reward, transition.observation,
                   transition.terminated, transition.truncated)
    return transition
