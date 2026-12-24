"""Post-run deterministic check of the joint score against expected reward."""
import importlib.util
import itertools
import math
from pathlib import Path

spec = importlib.util.spec_from_file_location("e022", Path(__file__).with_name("experiment.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def sigmoid(w):
    return 1 / (1 + math.exp(-w))


def expected(w, rule, c, eps, gradient=False):
    f, h, g = rule
    p = sigmoid(w[c])
    total = 0.0
    grad = [0.0] * 6
    for a, b in itertools.product(range(2), repeat=2):
        y = 2 + 2*c + (a ^ f)
        q = sigmoid(w[y])
        mu = m.mixture(q, eps)
        prob = (p if a else 1-p) * (mu if b else 1-mu)
        reward = float(a == (c ^ h ^ f) and b == (c ^ h ^ g))
        total += prob * reward
        grad[c] += prob * (reward-0.5) * (a-p)
        grad[y] += prob * (reward-0.5) * m.score(b,q,eps)
    return grad if gradient else total


def main():
    w = [-2., 1.3, 0.4, -1.7, 2.2, -0.6]
    h = 1e-5
    for rule in itertools.product(range(2), repeat=3):
        for c, eps in itertools.product(range(2), (0.05, 0.2, 0.35)):
            analytic = expected(w, rule, c, eps, True)
            for i in range(6):
                plus, minus = w.copy(), w.copy()
                plus[i] += h
                minus[i] -= h
                numeric = (expected(plus, rule, c, eps)-expected(minus, rule, c, eps))/(2*h)
                assert abs(analytic[i]-numeric) < 1e-8, (rule, c, eps, i)
    print("PASS joint expected-reward gradient")


if __name__ == "__main__":
    main()
