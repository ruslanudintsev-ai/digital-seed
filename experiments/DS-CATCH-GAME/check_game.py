"""Evaluator-only checks. No policy receives oracle actions or board width."""
from functools import lru_cache
import random
from game import Catch, HEIGHT, WIDTHS


@lru_cache(None)
def best(width, ball, paddle, remaining):
    if remaining == 0:
        return int(ball == paddle)
    return max(best(width, ball, max(0, min(width - 1, paddle + delta)), remaining - 1)
               for delta in (-1, 1))


def validate():
    cases = 0
    for width in WIDTHS.values():
        for ball in range(width):
            for paddle in range(width):
                assert best(width, ball, paddle, HEIGHT) == 1
                for mask in range(1 << HEIGHT):
                    game = Catch(width)
                    game.reset(ball, paddle)
                    p = paddle
                    for t in range(HEIGHT):
                        action = (mask >> t) & 1
                        p = max(0, min(width - 1, p + (-1 if action == 0 else 1)))
                        nxt, reward = game.step(action)
                        assert reward == (int(p == ball) if t == HEIGHT - 1 else 0)
                        assert nxt == (None if t == HEIGHT - 1 else (ball, p, t + 1))
                    cases += 1
    return cases


if __name__ == "__main__":
    print("PASS exhaustive action sequences:", validate())
