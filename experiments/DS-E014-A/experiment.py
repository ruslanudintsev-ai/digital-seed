"""Small causal, CPU-only DS-E014-A experiment. Python standard library only."""
import argparse
import copy
import hashlib
import itertools
import json
import math
import random
import statistics
import time
import unittest
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Observation:
    a: int
    b: int
    z1: int
    z2: int

    @property
    def x(self):
        return 3 * self.a + self.b


@dataclass(frozen=True, slots=True)
class Trial:
    obs: Observation
    outcome: int
    mode: int
    context: int


def permutation(rng, n=3):
    values = list(range(n))
    rng.shuffle(values)
    return values


def normalize(xs):
    s = sum(xs)
    return [x / s for x in xs] if s else [1 / len(xs)] * len(xs)


class World:
    """Evaluator only. A life owns its maps, RNG, schedule and noise."""
    def __init__(self, family, seed, null=False):
        self.family = family
        self.rng = r = random.Random(seed)
        self.null = null
        self.rejections = 0
        self.successors = []
        self.maps = []
        if family in ("A", "B"):
            while True:
                maps = []
                for _ in range(3):
                    m = [0, 1, 2] * 3
                    r.shuffle(m)
                    maps.append(m)
                successors = []
                for _ in range(3):
                    cycle = permutation(r, 9)
                    successors.append(dict(zip(cycle, cycle[1:] + cycle[:1])))
                distinct = all(sum(a != b for a, b in zip(maps[i], maps[j])) >= 3
                               for i in range(3) for j in range(i))
                transitions = all(sum(successors[i][x] != successors[j][x] for x in range(9)) >= 3
                                  for i in range(3) for j in range(i))
                if distinct and (family != "A" or transitions):
                    self.maps, self.successors = maps, successors
                    break
                self.rejections += 1
        elif family == "C":
            self.p = [permutation(r) for _ in range(3)]
            self.q = [permutation(r) for _ in range(3)]
            held_b = permutation(r)
            self.held = {(a, held_b[a]) for a in range(3)}
            self.train_pairs = [(a, b) for a in range(3) for b in range(3)
                                if (a, b) not in self.held]
        else:
            raise ValueError(family)
        # Independent relabelings preserve joint cue information.
        u, v, shifts = permutation(r), permutation(r), permutation(r)
        self.cues = []
        for d in shifts:
            cue = [0] * 3
            for z in range(3):
                cue[u[z]] = v[(z + d) % 3]
            self.cues.append(cue)
        self.context = r.randrange(3)
        self.prev_x = r.randrange(9)

    def modal(self, c, a, b):
        if self.family == "C":
            return (self.p[c][a] + self.q[c][b]) % 3
        return self.maps[c][3 * a + b]

    def evidence(self, obs, prev_x):
        """P(current sensory input | context, past), up to common factors."""
        if self.null:
            return [1.0] * 3
        if self.family == "A":
            return [0.7 if self.successors[c][prev_x] == obs.x else 0.3 / 8
                    for c in range(3)]
        return [0.8 if self.cues[c][obs.z1] == obs.z2 else 0.1 for c in range(3)]

    def step(self, context=None, held=False):
        r = self.rng
        if context is None:
            if r.random() < 1 / 96:
                self.context = (self.context + r.choice((1, 2))) % 3
        else:
            self.context = context
        c = self.context
        if self.family == "C":
            a, b = r.choice(sorted(self.held) if held else self.train_pairs)
        elif self.family == "A" and not self.null:
            nxt = self.successors[c][self.prev_x]
            x = nxt if r.random() < 0.7 else r.choice([i for i in range(9) if i != nxt])
            a, b = divmod(x, 3)
        else:
            a, b = divmod(r.randrange(9), 3)
        z1 = r.randrange(3)
        if self.family == "A" or self.null:
            z2 = r.randrange(3)
        else:
            target = self.cues[c][z1]
            z2 = target if r.random() < 0.8 else r.choice([i for i in range(3) if i != target])
        self.prev_x = 3 * a + b
        mode = self.modal(c, a, b)
        y = mode if r.random() >= 0.1 else (mode + r.choice((1, 2))) % 3
        return Trial(Observation(a, b, z1, z2), y, mode, c)


class RandomControl:
    def predict(self, obs):
        return [1 / 3] * 3

    def feedback(self, obs, y, reward, learn=True):
        pass


class Recency:
    """Per-x exponential outcome frequencies. No context or time supplied."""
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.table = [[1 / 3] * 3 for _ in range(9)]

    def predict(self, obs):
        return self.table[obs.x][:]

    def feedback(self, obs, y, reward, learn=True):
        if learn and y is not None:
            row = self.table[obs.x]
            for i in range(3):
                row[i] *= 1 - self.alpha
            row[y] += self.alpha


class Frequency:
    def __init__(self):
        self.counts = [1.0] * 3

    def predict(self, obs):
        return normalize(self.counts)

    def feedback(self, obs, y, reward, learn=True):
        if learn and y is not None:
            self.counts[y] += 1


class Repeat:
    """Scalar recency estimate of repetition of the last observed outcome."""
    def __init__(self):
        self.last = None
        self.rate = 1 / 3

    def predict(self, obs):
        if self.last is None:
            return [1 / 3] * 3
        return [self.rate if i == self.last else (1 - self.rate) / 2 for i in range(3)]

    def feedback(self, obs, y, reward, learn=True):
        if y is not None:
            if self.last is not None and learn:
                self.rate = 0.7 * self.rate + 0.3 * (y == self.last)
            self.last = y


class ContextStats:
    """Online three-state categorical HMM with soft-count updates.

    Learns transition evidence and outcome distributions from feedback.
    Initial asymmetric counts break label symmetry without world information.
    """
    def __init__(self, seed=17):
        r = random.Random(seed)
        self.belief = [1 / 3] * 3
        self.trans = [[[0.2 + r.random() * 0.15 for _ in range(9)]
                       for _ in range(9)] for _ in range(3)]
        self.cue = [[[0.3 + r.random() * 0.1 for _ in range(3)]
                     for _ in range(3)] for _ in range(3)]
        self.out = [[[0.5 + r.random() * 0.5 for _ in range(3)]
                     for _ in range(9)] for _ in range(3)]
        self.prev = None
        self.pending = None

    def feedback_reward(self, obs, action, reward, learn=True):
        """Reward-only diagnostic. Never receives the sensory outcome."""
        posterior, rows = self.pending
        allowed = [y for y in range(3) if (y == action) == bool(reward)]
        likelihood = [sum(rows[c][y] for y in allowed) for c in range(3)]
        posterior = normalize([p * l for p, l in zip(posterior, likelihood)])
        if learn:
            for c, w in enumerate(posterior):
                if self.prev is not None:
                    self.trans[c][self.prev][obs.x] += w
                self.cue[c][obs.z1][obs.z2] += w
                for y in allowed:
                    self.out[c][obs.x][y] += w * rows[c][y] / likelihood[c]
        self.belief = posterior
        self.prev = obs.x
        self.pending = None

    def predict(self, obs):
        prior = [sum(self.belief[j] * (95 / 96 if j == c else 1 / 192)
                     for j in range(3)) for c in range(3)]
        likelihood = []
        for c in range(3):
            tx = 1 / 9 if self.prev is None else normalize(self.trans[c][self.prev])[obs.x]
            tz = normalize(self.cue[c][obs.z1])[obs.z2]
            likelihood.append(tx * tz)
        posterior = normalize([p * l for p, l in zip(prior, likelihood)])
        rows = [normalize(self.out[c][obs.x]) for c in range(3)]
        self.pending = posterior, rows
        return [sum(posterior[c] * rows[c][y] for c in range(3)) for y in range(3)]

    def feedback(self, obs, y, reward, learn=True):
        posterior, rows = self.pending
        if y is not None:
            posterior = normalize([posterior[c] * rows[c][y] for c in range(3)])
        self.belief = posterior
        if learn and y is not None:
            for c, w in enumerate(posterior):
                if self.prev is not None:
                    self.trans[c][self.prev][obs.x] += w
                self.cue[c][obs.z1][obs.z2] += w
                self.out[c][obs.x][y] += w
        self.prev = obs.x
        self.pending = None


class ContextOracle:
    """Privileged evaluator diagnostic. Context is passed outside learner API."""
    def __init__(self, factor=False):
        self.factor = factor
        self.counts = [[[1.0] * 3 for _ in range(9)] for _ in range(3)]
        self.options = list(itertools.product(itertools.permutations(range(3)), repeat=2))
        self.weights = [[1.0] * len(self.options) for _ in range(3)]

    def predict(self, obs, context):
        if not self.factor:
            return normalize(self.counts[context][obs.x])
        weights = normalize(self.weights[context])
        return [sum(w * (0.9 if (p[obs.a] + q[obs.b]) % 3 == y else 0.05)
                    for w, (p, q) in zip(weights, self.options)) for y in range(3)]

    def feedback(self, obs, y, context, learn=True):
        if not learn:
            return
        if not self.factor:
            self.counts[context][obs.x][y] += 1
        else:
            row = self.weights[context]
            for i, (p, q) in enumerate(self.options):
                row[i] *= 0.9 if (p[obs.a] + q[obs.b]) % 3 == y else 0.05
            self.weights[context] = normalize(row)


class CueStats:
    """Structured HMM for B/C. Knows the cue permutation class, not its maps.

    The six permutations split into two possible disjoint triples. The hidden
    state stays within a triple. C additionally assumes additive mod-3 factors.
    Soft posterior updates are an online approximation.
    """
    def __init__(self, factor=False):
        self.perms = list(itertools.permutations(range(3)))
        self.groups = [[i for i, p in enumerate(self.perms)
                        if (p[1] - p[0]) % 3 == slope] for slope in (1, 2)]
        self.factor = factor
        self.options = list(itertools.product(self.perms, repeat=2))
        self.belief = [1 / 6] * 6
        self.counts = [[[1.0] * 3 for _ in range(9)] for _ in range(6)]
        self.weights = [[1 / 36] * 36 for _ in range(6)]
        self.pending = None

    def predict(self, obs):
        prior = [0.0] * 6
        for group in self.groups:
            for i in group:
                prior[i] = sum(self.belief[j] * (95 / 96 if i == j else 1 / 192)
                               for j in group)
        post = normalize([prior[i] * (0.8 if p[obs.z1] == obs.z2 else 0.1)
                          for i, p in enumerate(self.perms)])
        if self.factor:
            rows = [[sum(w * (0.9 if (p[obs.a] + q[obs.b]) % 3 == y else 0.05)
                         for w, (p, q) in zip(self.weights[i], self.options))
                     for y in range(3)] for i in range(6)]
        else:
            rows = [normalize(self.counts[i][obs.x]) for i in range(6)]
        self.pending = post, rows
        return [sum(post[i] * rows[i][y] for i in range(6)) for y in range(3)]

    def feedback(self, obs, y, reward, learn=True):
        post, rows = self.pending
        if y is not None:
            post = normalize([post[i] * rows[i][y] for i in range(6)])
        self.belief = post
        if learn and y is not None:
            for i, responsibility in enumerate(post):
                if self.factor:
                    updated = [w * (0.9 if (p[obs.a] + q[obs.b]) % 3 == y else 0.05)
                               ** responsibility
                               for w, (p, q) in zip(self.weights[i], self.options)]
                    self.weights[i] = normalize(updated)
                else:
                    self.counts[i][obs.x][y] += responsibility
        self.pending = None


class KnownFilter:
    """Privileged ceiling: knows the world's maps and cue dynamics, not context."""
    def __init__(self, world):
        self.world = world
        self.belief = [1 / 3] * 3
        self.prev = None
        self.pending = None

    def predict(self, obs):
        prior = [sum(self.belief[j] * (95 / 96 if j == i else 1 / 192)
                     for j in range(3)) for i in range(3)]
        ev = [1.0] * 3 if self.prev is None else self.world.evidence(obs, self.prev)
        post = normalize([p * e for p, e in zip(prior, ev)])
        rows = [[0.9 if self.world.modal(c, obs.a, obs.b) == y else 0.05
                 for y in range(3)] for c in range(3)]
        self.pending = post, rows, obs.x
        return [sum(post[c] * rows[c][y] for c in range(3)) for y in range(3)]

    def feedback(self, obs, y, reward, learn=True):
        post, rows, self.prev = self.pending
        self.belief = (normalize([post[c] * rows[c][y] for c in range(3)])
                       if y is not None else post)
        self.pending = None


def choose(probs, rng):
    best = max(probs)
    return rng.choice([i for i, p in enumerate(probs) if abs(p - best) < 1e-12])


def score(probs, trial, rng):
    action = choose(probs, rng)
    return (int(action == trial.outcome), int(action == trial.mode),
            -math.log(max(probs[trial.outcome], 1e-15)), trial.outcome, action), action


def run_stream(model, trials, seed, learn=True, oracle=False, rng=None):
    rng = rng if rng is not None else random.Random(seed)
    scores = []
    for t in trials:
        p = model.predict(t.obs, t.context) if oracle else model.predict(t.obs)
        s, action = score(p, t, rng)
        scores.append(s)
        if oracle:
            model.feedback(t.obs, t.outcome, t.context, learn)
        elif isinstance(model, RewardOnly):
            model.feedback_reward(t.obs, action, int(action == t.outcome))
        else:
            model.feedback(t.obs, t.outcome, float(action == t.outcome), learn)
    return scores


class RewardOnly(ContextStats):
    """Same model class, with chosen-action reward instead of outcome labels."""


def mean_scores(scores):
    recalls = [statistics.fmean(row[0] for row in scores if row[3] == y)
               for y in range(3) if any(row[3] == y for row in scores)]
    return dict(n=len(scores), accuracy=statistics.fmean(r[0] for r in scores),
                balanced_accuracy=statistics.fmean(recalls),
                modal_accuracy=statistics.fmean(r[1] for r in scores),
                log_loss=statistics.fmean(r[2] for r in scores))


def slow_hash(model):
    # Fast belief, previous observation and pending prediction may evolve in probes.
    if isinstance(model, ContextStats):
        state = (model.trans, model.cue, model.out)
    elif isinstance(model, Recency):
        state = model.table
    elif isinstance(model, ContextOracle):
        state = (model.counts, model.weights)
    elif isinstance(model, CueStats):
        state = (model.counts, model.weights)
    elif isinstance(model, Frequency):
        state = model.counts
    elif isinstance(model, Repeat):
        state = model.rate
    else:
        state = ()
    return hashlib.sha256(repr(state).encode()).hexdigest()


def frozen_probe(model, prefix, probes, seed, oracle=False):
    clone = copy.deepcopy(model)
    before = slow_hash(clone)
    rng = random.Random(seed)
    scores = []
    for is_probe, trials in ((False, prefix), (True, probes)):
        for t in trials:
            p = clone.predict(t.obs, t.context) if oracle else clone.predict(t.obs)
            s, action = score(p, t, rng)
            if is_probe:
                scores.append(s)
            # Prefix outcomes are sensory feedback. Probe outcomes are withheld.
            y = None if is_probe else t.outcome
            if isinstance(clone, RewardOnly):
                if y is None:
                    clone.feedback(t.obs, None, None, False)
                else:
                    clone.feedback_reward(t.obs, action, int(action == y), False)
            elif oracle:
                if y is not None:
                    clone.feedback(t.obs, y, t.context, False)
            else:
                clone.feedback(t.obs, y, None, False)
    assert slow_hash(clone) == before, "frozen slow state changed"
    return mean_scores(scores)


def factory(name, family):
    if name == "random":
        return RandomControl()
    if name == "frequency":
        return Frequency()
    if name == "repeat":
        return Repeat()
    if name == "recency":
        return Recency()
    if name == "context":
        return ContextStats()
    if name == "reward_only":
        return RewardOnly()
    if name == "cue":
        return CueStats()
    if name == "oracle":
        return ContextOracle()
    if name == "factor_oracle":
        return ContextOracle(factor=True)
    if name == "factor":
        return CueStats(factor=True)
    raise ValueError(name)


def aba_trials(family, seed):
    world = World(family, seed)
    rng = random.Random(seed ^ 0xABAB)
    a, b, _ = permutation(rng)
    lengths = [rng.randint(64, 128) for _ in range(3)]
    segments = [[world.step(c) for _ in range(n)] for c, n in zip((a, b, a), lengths)]
    # Independent fresh A prefix/probes, with the same life maps.
    probe_world = copy.deepcopy(world)
    probe_world.rng = random.Random(seed ^ 0xF00D)
    prefix = [probe_world.step(a) for _ in range(32)]
    probes = [probe_world.step(a) for _ in range(64)]
    return segments, prefix, probes


def acquisition_probes(family, seed):
    """Independent continuations at fixed checkpoints; never returned to training."""
    world = World(family, seed)
    probes = {}
    for step in range(1, 1025):
        world.step()
        if step in (64, 128, 256, 512, 1024):
            clone = copy.deepcopy(world)
            clone.rng = random.Random(seed ^ (step << 20))
            probes[step] = [clone.step() for _ in range(64)]
    return probes


def summarize(rows):
    keys = ("accuracy", "balanced_accuracy", "modal_accuracy", "log_loss")
    return {k: statistics.fmean(row[k] for row in rows) for k in keys}


def paired_interval(a, b, seed=912, n=2000):
    """Paired bootstrap over independent lives, not individual steps."""
    assert len(a) == len(b) and a
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    draws = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return dict(delta=statistics.fmean(d), ci95=[draws[int(0.025 * n)], draws[int(0.975 * n)]])


def evaluate(seeds, families):
    result = {}
    for family in families:
        records = []
        for seed in seeds:
            world = World(family, seed)
            if family == "C":
                # No candidate search or selection on C. Fixed diagnostic controls only.
                train = [world.step() for _ in range(1024)]
                probes = [world.step(held=True) for _ in range(192)]
                row = {"seed": seed, "rejections": world.rejections, "methods": {}}
                for name in ("factor_oracle", "oracle", "factor"):
                    model = factory(name, family)
                    privileged = name.endswith("oracle")
                    run_stream(model, train, seed, oracle=privileged)
                    before = slow_hash(model)
                    rng = random.Random(seed)
                    scores = []
                    for t in probes:
                        p = model.predict(t.obs, t.context) if privileged else model.predict(t.obs)
                        s, _ = score(p, t, rng)
                        scores.append(s)
                        if not privileged:
                            model.feedback(t.obs, None, None, False)
                    assert slow_hash(model) == before
                    row["methods"][name] = mean_scores(scores)
                ceiling = KnownFilter(world)
                run_stream(ceiling, train, seed)
                rng = random.Random(seed)
                scores = []
                for t in probes:
                    p = ceiling.predict(t.obs)
                    s, _ = score(p, t, rng)
                    scores.append(s)
                    ceiling.feedback(t.obs, None, None, False)
                row["methods"]["known_filter"] = mean_scores(scores)
            else:
                stream = [world.step() for _ in range(1024)]
                check_probes = acquisition_probes(family, seed)
                segments, prefix, probes = aba_trials(family, seed ^ 0xABC000)
                row = {"seed": seed, "rejections": world.rejections, "methods": {}}
                names = ["random", "frequency", "repeat", "recency", "context",
                         "reward_only", "oracle"]
                if family == "B":
                    names.append("cue")
                for name in names:
                    privileged = name == "oracle"
                    model = factory(name, family)
                    scores = []
                    checkpoints = {}
                    rng = random.Random(seed)
                    previous = 0
                    for n, probe in check_probes.items():
                        scores.extend(run_stream(model, stream[previous:n], seed,
                                                 oracle=privileged, rng=rng))
                        checkpoints[str(n)] = frozen_probe(model, [], probe, seed, privileged)
                        previous = n
                    threshold = next((int(n) for n, v in checkpoints.items()
                                      if v["accuracy"] >= 0.7), None)
                    acquisition = {str(n): mean_scores(scores[:n]) for n in (256, 512, 1024)}
                    model = factory(name, family)
                    first = run_stream(model, segments[0], seed, oracle=privileged)
                    after_a = frozen_probe(model, prefix, probes, seed, privileged)
                    middle = run_stream(model, segments[1], seed, oracle=privileged)
                    after_b = frozen_probe(model, prefix, probes, seed, privileged)
                    returned = run_stream(model, segments[2], seed, oracle=privileged)
                    naive = run_stream(factory(name, family), segments[2], seed, oracle=privileged)
                    row["methods"][name] = dict(
                        acquisition=acquisition, acquisition_probes=checkpoints,
                        first_70=threshold, a=mean_scores(first), b=mean_scores(middle),
                        frozen_a=after_a, frozen_after_b=after_b,
                        return5=mean_scores(returned[:5]), return32=mean_scores(returned[:32]),
                        naive5=mean_scores(naive[:5]), naive32=mean_scores(naive[:32]))
                ceiling = KnownFilter(world)
                scores = run_stream(ceiling, stream, seed)
                row["methods"]["known_filter"] = {"acquisition": {"1024": mean_scores(scores)}}
            records.append(row)
        summary = {}
        for name in records[0]["methods"]:
            ms = [r["methods"][name] for r in records]
            if family == "C":
                summary[name] = summarize(ms)
            else:
                summary[name] = {"acquisition": {
                    n: summarize([m["acquisition"][n] for m in ms])
                    for n in ms[0]["acquisition"]}}
                if name != "known_filter":
                    for metric in ("a", "b", "frozen_a", "frozen_after_b", "return5",
                                   "return32", "naive5", "naive32"):
                        summary[name][metric] = summarize([m[metric] for m in ms])
                    summary[name]["acquisition_probes"] = {
                        n: summarize([m["acquisition_probes"][n] for m in ms])
                        for n in ms[0]["acquisition_probes"]}
                    summary[name]["censored_at_1024"] = sum(m["first_70"] is None for m in ms)
                    summary[name]["retention"] = paired_interval(
                        [m["frozen_after_b"]["accuracy"] for m in ms],
                        [m["frozen_a"]["accuracy"] for m in ms])
                    summary[name]["return_gain"] = paired_interval(
                        [m["return32"]["accuracy"] for m in ms],
                        [m["naive32"]["accuracy"] for m in ms])
        contrasts = {}
        if family == "C":
            pairs = (("factor", "oracle"), ("factor_oracle", "factor"),
                     ("known_filter", "factor"))
            for a, b in pairs:
                contrasts[a + "_minus_" + b] = paired_interval(
                    [r["methods"][a]["accuracy"] for r in records],
                    [r["methods"][b]["accuracy"] for r in records])
        else:
            pairs = [("context", "recency"), ("context", "reward_only")]
            if family == "B":
                pairs.append(("cue", "context"))
            for a, b in pairs:
                contrasts[a + "_minus_" + b] = paired_interval(
                    [r["methods"][a]["acquisition"]["1024"]["accuracy"] for r in records],
                    [r["methods"][b]["acquisition"]["1024"]["accuracy"] for r in records])
        result[family] = {"summary": summary, "contrasts": contrasts, "lives": records}
    return result


class Checks(unittest.TestCase):
    def test_interface(self):
        self.assertEqual([f.name for f in fields(Observation)], ["a", "b", "z1", "z2"])
        self.assertFalse(hasattr(Observation(0, 1, 2, 0), "__dict__"))

    def test_prefix_and_hidden_substitution(self):
        for family in "AB":
            a, b = World(family, 987), World(family, 987)
            first = [a.step() for _ in range(80)]
            second = [b.step() for _ in range(80)]
            self.assertEqual(first, second)
            b.rng.seed(9999)
            self.assertNotEqual([a.step() for _ in range(20)], [b.step() for _ in range(20)])
            for name in ("random", "frequency", "repeat", "recency", "context", "cue"):
                m, n = factory(name, family), factory(name, family)
                for t in first:
                    altered = Trial(t.obs, t.outcome, (t.mode + 1) % 3, (t.context + 1) % 3)
                    self.assertEqual(m.predict(t.obs), n.predict(altered.obs))
                    m.feedback(t.obs, t.outcome, 0)
                    n.feedback(altered.obs, altered.outcome, 0)

    def test_life_maps_and_cues(self):
        for family in "ABC":
            a, b = World(family, 100), World(family, 101)
            if family == "C":
                self.assertNotEqual((a.p, a.q), (b.p, b.q))
                self.assertEqual(len(a.train_pairs), 6)
                self.assertTrue(all((t.obs.a, t.obs.b) not in a.held
                                    for t in (a.step() for _ in range(100))))
            else:
                self.assertNotEqual(a.maps, b.maps)
                self.assertTrue(all(sum(x != y for x, y in zip(a.maps[i], a.maps[j])) >= 3
                                    for i in range(3) for j in range(i)))
            self.assertTrue(all(len(set(a.cues[i][z] for i in range(3))) == 3
                                for z in range(3)))

    def test_factor_identifiability(self):
        options = list(itertools.product(itertools.permutations(range(3)), repeat=2))
        for seed in range(20):
            w = World("C", seed)
            for p, q in options:
                matches = [(u, v) for u, v in options
                           if all((p[a] + q[b]) % 3 == (u[a] + v[b]) % 3
                                  for a, b in w.train_pairs)]
                self.assertTrue(all(all((p[a] + q[b]) % 3 == (u[a] + v[b]) % 3
                                        for a, b in w.held) for u, v in matches))

    def test_null_evidence(self):
        for family in "ABC":
            w = World(family, 314, null=True)
            for a, b, z1, z2 in itertools.product(range(3), repeat=4):
                self.assertEqual(w.evidence(Observation(a, b, z1, z2), 0), [1.0] * 3)

    def test_frozen_isolation(self):
        for name in ("frequency", "repeat", "recency", "context", "cue", "factor",
                     "oracle", "factor_oracle"):
            model = factory(name, "B")
            privileged = name.endswith("oracle")
            w = World("B", 123)
            stream = [w.step() for _ in range(30)]
            run_stream(model, stream[:20], 7, oracle=privileged)
            before = slow_hash(model)
            frozen_probe(model, stream[20:25], stream[25:], 7, privileged)
            self.assertEqual(before, slow_hash(model))

    def test_noise_and_normalization(self):
        for family in "ABC":
            w = World(family, 42)
            trials = [w.step() for _ in range(12000)]
            error = statistics.fmean(t.outcome != t.mode for t in trials)
            self.assertLess(abs(error - 0.1), 0.015)
            for name in ("random", "recency", "context", "cue", "factor"):
                m = factory(name, family)
                for t in trials[:40]:
                    p = m.predict(t.obs)
                    self.assertAlmostEqual(sum(p), 1)
                    self.assertTrue(all(math.isfinite(x) and x >= 0 for x in p))
                    m.feedback(t.obs, t.outcome, 0)

    def test_reward_is_separate(self):
        w = World("B", 15)
        m, n = ContextStats(), ContextStats()
        for t in (w.step() for _ in range(30)):
            self.assertEqual(m.predict(t.obs), n.predict(t.obs))
            m.feedback(t.obs, t.outcome, 0)
            n.feedback(t.obs, t.outcome, 1)

    def test_reward_only_update(self):
        obs = Observation(0, 1, 2, 0)
        a, b = RewardOnly(), RewardOnly()
        self.assertEqual(a.predict(obs), b.predict(obs))
        a.feedback_reward(obs, 0, 0)
        b.feedback_reward(obs, 0, 0)
        self.assertEqual(slow_hash(a), slow_hash(b))
        self.assertEqual(a.belief, b.belief)

    def test_future_isolation(self):
        for family in "ABC":
            w = World(family, 1337)
            prefix = [w.step() for _ in range(50)]
            alternate = copy.deepcopy(w)
            alternate.rng.seed(99)
            stream_a = prefix + [w.step() for _ in range(20)]
            stream_b = prefix + [alternate.step() for _ in range(20)]
            self.assertNotEqual(stream_a[50:], stream_b[50:])
            a, b = ContextStats(), ContextStats()
            for x, y in zip(stream_a[:50], stream_b[:50]):
                self.assertEqual(a.predict(x.obs), b.predict(y.obs))
                a.feedback(x.obs, x.outcome, 0)
                b.feedback(y.obs, y.outcome, 0)


def null_diagnostics(seeds):
    rows = []
    for family in "AB":
        for seed in seeds:
            w = World(family, seed, null=True)
            f = KnownFilter(w)
            m = ContextStats()
            rng = random.Random(seed)
            hits = []
            for _ in range(1024):
                t = w.step()
                # No current outcome is used in the prediction.
                p = m.predict(t.obs)
                s, action = score(p, t, rng)
                f.predict(t.obs)
                prior = f.pending[0][t.context]
                f.feedback(t.obs, t.outcome, None)
                hits.append((s[0], prior, f.belief[t.context]))
                m.feedback(t.obs, t.outcome, float(action == t.outcome))
            rows.append(dict(family=family, seed=seed,
                             accuracy=statistics.fmean(x[0] for x in hits),
                             true_context_probability_before=statistics.fmean(x[1] for x in hits),
                             true_context_probability_after=statistics.fmean(x[2] for x in hits)))
    return rows


def symbol_diagnostics(seeds):
    """Fit one-symbol tables on different lives from those used for scoring."""
    result = {}
    for family in "AB":
        tables = {key: {} for key in ("a", "b", "z1", "z2", "x")}
        hits = {key: [0, 0, 0] for key in tables}
        for index, seed in enumerate(seeds):
            w = World(family, seed ^ 0x123456)
            for _ in range(1024):
                t = w.step()
                for key in tables:
                    v = getattr(t.obs, key)
                    counts = tables[key].setdefault(v, [[1] * 3 for _ in range(2)])
                    if index < len(seeds) // 2:
                        counts[0][t.context] += 1
                        counts[1][t.outcome] += 1
                    else:
                        for j, target in enumerate((t.context, t.outcome)):
                            best = max(range(3), key=lambda c: counts[j][c])
                            hits[key][j] += best == target
                        hits[key][2] += 1
        result[family] = {key: dict(context_accuracy=h[0] / h[2],
                                    outcome_accuracy=h[1] / h[2], n=h[2])
                          for key, h in hits.items()}
    return result


def shuffled_diagnostics(seeds):
    result = {}
    for family in "AB":
        acc = []
        for seed in seeds:
            w = World(family, seed ^ 0xA11CE)
            trials = [w.step() for _ in range(1024)]
            labels = [t.outcome for t in trials]
            random.Random(seed).shuffle(labels)
            shuffled = [Trial(t.obs, y, y, t.context) for t, y in zip(trials, labels)]
            scores = run_stream(ContextStats(), shuffled, seed)
            acc.append(mean_scores(scores)["accuracy"])
        result[family] = acc
    return result


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--dev", action="store_true")
    group.add_argument("--test", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
        raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
    start = time.process_time()
    # Disjoint seed ranges. C is never evaluated on dev or used to select settings.
    seeds = list(range(11000, 11004) if args.dev else range(21000, 21016))
    families = "AB" if args.dev else "ABC"
    result = dict(config=dict(version=1, split="dev" if args.dev else "test",
                              seeds=seeds, families=list(families), steps=1024,
                              cue_switch_probability=1 / 96, noise=0.1,
                              aba_lengths=[64, 128], prefix=32, frozen_probes=64,
                              c_probes=192, candidates_trained=False),
                  results=evaluate(seeds, families), null=null_diagnostics(seeds),
                  symbols=symbol_diagnostics(seeds), shuffled=shuffled_diagnostics(seeds))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for family, data in result["results"].items():
        print(family, {name: round(m["accuracy"] if family == "C" else
                                   m["acquisition"]["1024"]["accuracy"], 4)
                       for name, m in data["summary"].items()})
    print(f"CPU seconds: {time.process_time() - start:.2f}")


if __name__ == "__main__":
    main()
