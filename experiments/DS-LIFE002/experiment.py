"""LIFE002 diagnostic copies only. No map enters LocalMixture."""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from digital_seed.local_mixture import LocalMixture, distribution
from digital_seed.lifelong import peak_working_set

spec = importlib.util.spec_from_file_location(
    "life001", ROOT / "experiments/DS-LIFE001/experiment.py")
life = importlib.util.module_from_spec(spec)
spec.loader.exec_module(life)
HERE = Path(__file__).resolve().parent
DEV = range(953001, 953005)
CHECK = range(953100, 953112)
START = time.process_time()
WALL_START = time.monotonic()


def guard():
    if time.monotonic() - WALL_START > 300:
        raise RuntimeError("300 wall seconds exceeded")
    if time.process_time() - START > 120:
        raise RuntimeError("120 CPU seconds exceeded")
    rss = peak_working_set()
    if rss is None or rss > 512 * 1024**2:
        raise RuntimeError("RSS unavailable or above 512 MiB")


def step(m, e, learn=True):
    p = m.predict(life.obs(e))
    m.feedback(e[4], learn=learn)
    return p


def histories(seed):
    maps, _ = life.world(seed + 1000000)
    rng = random.Random(seed + 2000000)
    warm, other = LocalMixture(), LocalMixture()
    for phase, n, salt in ((0, 1024, 100), (1, 1024, 101), (0, 512, 102)):
        for i, e in enumerate(life.stream(seed, phase, n, salt)):
            if i % 32 == 0:
                guard()
            x = 3 * e[0] + e[1]
            y = maps[phase][x]
            if rng.random() >= .9:
                y = (y + rng.choice((1, 2))) % 3
            step(warm, e)
            step(other, (*e[:4], y))
    return warm, other


def interventions(warm, maps, seed):
    a, b, c = maps
    new = {x for x in range(9) if a[x] == b[x] and b[x] != c[x]}
    same = {x for x in range(9) if b[x] == c[x]}
    assert len(new) == 3 and len(same) == 5
    rows = [(i, int(k)) for i, comp in enumerate(warm.components)
            for k in comp["outcome"]]
    selected = [(i, x) for i, x in rows if x in new]
    available = [(i, x) for i, x in rows if x in same]
    if len(available) < len(selected):
        raise ValueError("Insufficient unchanged rows for exact matching")
    rng = random.Random(seed + 3000000)
    controls = rng.sample(available, len(selected))
    random_rows = rng.sample(rows, len(selected))
    arms = {"warm": copy.deepcopy(warm), "fresh": LocalMixture()}
    removals = {"new": selected, "unchanged": controls,
                "random": random_rows, "all": rows}
    for name, chosen in removals.items():
        m = copy.deepcopy(warm)
        for i, x in chosen:
            del m.components[i]["outcome"][str(x)]
        m.streak, m.buffer = 0, []
        arms[name] = m
    for name in ("buffer_reset", "transient_reset"):
        m = copy.deepcopy(warm)
        m.streak, m.buffer = 0, []
        if name == "transient_reset":
            m.belief = [1 / len(m.components)] * len(m.components)
            m.prev = None
        arms[name] = m
    return arms, new, same, {k: len(v) for k, v in removals.items()}


def retention(m, seed):
    result = {}
    for phase in (0, 1):
        clone = copy.deepcopy(m)
        for e in life.stream(seed, phase, 32, 710000 + phase):
            step(clone, e, False)
        seq = life.stream(seed, phase, 128, 720000 + phase)
        result[str(phase)] = sum(
            max(range(3), key=p.__getitem__) == e[4]
            for e in seq for p in [step(clone, e, False)]) / len(seq)
    return result


def evaluate(m, seq, maps, new, same):
    groups = {k: dict(n=0, errors=0, confidence=0., bits=0.,
                       gate_disagrees=0, old_mass=0., outcome_mass=0.,
                       belief_max=0., updates=0, growth=0, selections={})
              for k in ("all", "new", "unchanged", "other_changed")}
    for t, e in enumerate(seq):
        if t % 32 == 0:
            guard()
        x = 3 * e[0] + e[1]
        p = m.predict(life.obs(e))
        _, _, _, weights, rows = m.pending
        post = [w * row[e[4]] for w, row in zip(weights, rows)]
        winner = max(range(len(post)), key=post.__getitem__)
        gate = max(range(len(weights)), key=weights.__getitem__)
        old = maps[1][x]
        # Evaluator-only diagnostics of the selected component before update.
        counts = m.components[winner]["outcome"].get(str(x), [.5] * 3)
        old_mass = counts[old] / sum(counts)
        total = sum(post)
        old_updates, old_n = m.updates, len(m.components)
        m.feedback(e[4])
        key = "new" if x in new else "unchanged" if x in same else "other_changed"
        for label in ("all", key):
            g = groups[label]
            g["n"] += 1
            g["errors"] += max(range(3), key=p.__getitem__) != e[4]
            g["confidence"] += max(p)
            g["bits"] -= math.log2(max(p[e[4]], 1e-15))
            g["gate_disagrees"] += gate != winner
            g["old_mass"] += old_mass
            g["outcome_mass"] += total
            g["belief_max"] += max(m.belief)
            g["updates"] += m.updates - old_updates
            g["growth"] += len(m.components) - old_n
            sk = str(winner)
            g["selections"][sk] = g["selections"].get(sk, 0) + 1
    return groups


def run(seed):
    maps, _ = life.world(seed)
    warm, other = histories(seed)
    arms, new, same, removed = interventions(warm, maps, seed)
    arms["unrelated"] = other
    seq = life.stream(seed, 2, 128, 103)
    result = {"seed": seed, "removed": removed, "arms": {}}
    for name, m in arms.items():
        before = retention(m, seed)
        initial = {"components": len(m.components), "updates": m.updates,
                   "outcome_rows": sum(len(c["outcome"]) for c in m.components),
                   "belief": m.belief.copy()}
        groups = evaluate(m, seq, maps, new, same)
        result["arms"][name] = {"before": before, "after": retention(m, seed),
                                "initial": initial, "groups": groups,
                                "final_components": len(m.components),
                                "final_updates": m.updates}
    return result


def sha(path):
    return hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()


def verify():
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf8"))
    for name, expected in manifest["sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen file changed: " + name)


def bootstrap(values):
    rng = random.Random(953999)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n
                   for _ in range(2000))
    return [statistics.mean(values), means[49], means[1949]]


def summarize(rows):
    def acc(row, arm, group="all"):
        g = row["arms"][arm]["groups"][group]
        return 1 - g["errors"] / g["n"]
    names = rows[0]["arms"]
    summary = {"accuracy": {a: {g: bootstrap([acc(r, a, g) for r in rows])
                                  for g in ("all", "new", "unchanged", "other_changed")}
                             for a in names}}
    summary["contrasts"] = {}
    for a, b in (("warm", "fresh"), ("warm", "unrelated"),
                 ("new", "unchanged"), ("new", "random"),
                 ("new", "buffer_reset"), ("all", "buffer_reset"),
                 ("transient_reset", "warm"), ("buffer_reset", "warm")):
        summary["contrasts"][a + "-" + b] = bootstrap(
            [acc(r, a) - acc(r, b) for r in rows])
    interaction = bootstrap([(acc(r, "new", "new") - acc(r, "unchanged", "new"))
                             - (acc(r, "new", "unchanged") -
                                acc(r, "unchanged", "unchanged")) for r in rows])
    direct = summary["contrasts"]["new-unchanged"]
    summary["interaction"] = interaction
    summary["specificity_supported"] = all(v[0] >= .03 and v[1] > 0
                                           for v in (direct, interaction))
    summary["retention"] = {a: {p: bootstrap([r["arms"][a]["after"][p] -
                       r["arms"][a]["before"][p] for r in rows])
                       for p in ("0", "1")} for a in names}
    summary["diagnostics"] = {}
    for a in names:
        summary["diagnostics"][a] = {}
        for group in ("all", "new", "unchanged", "other_changed"):
            gs = [r["arms"][a]["groups"][group] for r in rows]
            n = sum(g["n"] for g in gs)
            summary["diagnostics"][a][group] = {
                "n": n, **{k: sum(g[k] for g in gs) / n for k in
                ("confidence", "bits", "gate_disagrees", "old_mass",
                 "outcome_mass", "belief_max", "updates", "growth")}}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "check"), required=True)
    args = parser.parse_args()
    verify()
    path = HERE / ("raw-" + args.split + ".json")
    if path.exists():
        raise FileExistsError(path)
    rows = []
    try:
        for seed in (DEV if args.split == "dev" else CHECK):
            rows.append(run(seed))
    except Exception:
        (HERE / ("partial-" + args.split + ".json")).write_text(
            json.dumps(rows), encoding="utf8")
        raise
    summary = summarize(rows)
    guard()
    summary["cpu_seconds"] = time.process_time() - START
    summary["peak_rss_bytes"] = peak_working_set()
    path.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf8")
    (HERE / ("summary-" + args.split + ".json")).write_text(
        json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps({k: summary[k] for k in ("specificity_supported", "cpu_seconds",
                                              "peak_rss_bytes")}))


if __name__ == "__main__":
    main()
