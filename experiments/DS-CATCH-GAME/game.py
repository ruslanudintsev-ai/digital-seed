"""Small standalone Catch game. Observations are (ball_x, paddle_x, row)."""
import argparse
import random

HEIGHT = 5
WIDTHS = {"A": 5, "B": 6}


class Catch:
    def __init__(self, width=5):
        if width < 2:
            raise ValueError("width must be at least two")
        self.width = width
        self.obs = None

    def reset(self, ball_x, paddle_x):
        if not (0 <= ball_x < self.width and 0 <= paddle_x < self.width):
            raise ValueError("position outside board")
        self.obs = (ball_x, paddle_x, 0)
        return self.obs

    def step(self, action):
        if self.obs is None:
            raise RuntimeError("reset required")
        if action not in (0, 1):
            raise ValueError("action must be 0 (left) or 1 (right)")
        ball, paddle, row = self.obs
        paddle = max(0, min(self.width - 1, paddle + (-1 if action == 0 else 1)))
        row += 1
        if row == HEIGHT:
            self.obs = None
            return None, int(ball == paddle)
        self.obs = (ball, paddle, row)
        return self.obs, 0

    def render(self):
        if self.obs is None:
            return "(terminal)"
        ball, paddle, row = self.obs
        lines = []
        for y in range(HEIGHT):
            lines.append("|" + "".join("O" if y == row and x == ball else " "
                                       for x in range(self.width)) + "|")
        lines.append("|" + "".join("=" if x == paddle else " " for x in range(self.width)) + "|")
        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Play standalone ASCII Catch")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    game = Catch()
    while True:
        game.reset(rng.randrange(game.width), rng.randrange(game.width))
        while game.obs is not None:
            print(game.render())
            key = input("a left, d right, q quit > ").strip().lower()
            if key == "q":
                return
            if key not in ("a", "d"):
                continue
            nxt, reward = game.step(int(key == "d"))
            if nxt is None:
                print("Caught!" if reward else "Missed!")
        if input("Enter to play again, q to quit > ").strip().lower() == "q":
            return


if __name__ == "__main__":
    main()
