"""DS-E021: isolated diagnostic using the unchanged E020 learner and world."""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import time

P = Path(__file__).resolve().parents[1] / "DS-E020" / "experiment.py"
spec = importlib.util.spec_from_file_location("e020", P)
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
SEEDS = tuple(range(140000, 140008))
N_A, N_B = 2000, 1000


def index(y, cue, contextual):
    return y + (4 * cue if contextual else 0)


def make_clone(base, reset):
    a = copy.deepcopy(base)
    a.w = list(base.w) + list(base.w[2:6])
    if reset:
        a.w[2:] = [0.0] * 8
    return a


def run(a, rule, seed, n, contextual=False, cue=0, original=False):
    world = e.World(rule, seed)
    blocks = []
    for t in range(n):
        x = world.start()
        act = a.choose(x, a.rng)
        y = world.act(act)
        j = y if original else index(y, cue, contextual)
        p = a.probability(j)
        b = a.choose(j, a.rng)
        reward, parts = world.act(b)
        correct = (y - 2) % 2 ^ rule[2]
        old = a.w[j]
        a.learn(x, act, j, b, reward)
        sign = 2 * correct - 1
        if t % 100 == 0:
            blocks.append(dict(n=0, reward=0, first=0, second=0,
                               p_correct=0.0, signed_delta=0.0))
        v = blocks[-1]
        v["n"] += 1
        v["reward"] += reward
        v["first"] += int(parts[0])
        v["second"] += int(parts[1])
        v["p_correct"] += p if correct else 1-p
        v["signed_delta"] += sign * (a.w[j] - old)
    return blocks


def probe(a, rule, contextual=False, cue=0, original=False):
    # Exact expectation over the two equiprobable observations and stochastic actions.
    before = e.digest(a.state())
    f, h, g = rule
    reward = second = signed = greedy = 0.0
    for c in range(2):
        first = c ^ h ^ f
        p = a.probability(c)
        pf = p if first else 1-p
        s = c ^ h
        y = 2 + 2*c + s
        j = y if original else index(y, cue, contextual)
        correct = s ^ g
        p2 = a.probability(j)
        pc = p2 if correct else 1-p2
        reward += pf * pc / 2
        second += pc / 2
        signed += (2*correct-1) * a.w[j] / 2
        gf = 0.5 if p == 0.5 else float((p > 0.5) == first)
        gs = 0.5 if p2 == 0.5 else float((p2 > 0.5) == correct)
        greedy += gf * gs / 2
    assert before == e.digest(a.state())
    return dict(success=reward, second_on_correct_path=second,
                signed_logit=signed, greedy=greedy)


def life(seed):
    A, B, _ = e.rules(seed)
    base = e.Agent("local", seed + 17)
    acq = run(base, A, seed + 100, N_A, original=True)
    result = dict(seed=seed, acquisition=acq, conditions={})
    for contextual in (False, True):
        for reset in (False, True):
            a = make_clone(base, reset)
            label = f"cue{int(contextual)}_reset{int(reset)}"
            pre = probe(a, A, contextual, 0)
            initial = probe(a, B, contextual, 1)
            blocks = run(a, B, seed + 400, N_B, contextual, 1)
            result["conditions"][label] = dict(a_before=pre, b_before=initial,
                blocks=blocks, b_after=probe(a, B, contextual, 1),
                a_return_zero=probe(a, A, contextual, 0))
    unchanged = copy.deepcopy(base)
    before = probe(unchanged, A, original=True)
    blocks = run(unchanged, B, seed + 400, N_B, original=True)
    assert blocks == result["conditions"]["cue0_reset0"]["blocks"]
    assert probe(unchanged, B, original=True) == result["conditions"]["cue0_reset0"]["b_after"]
    result["unchanged_e020"] = dict(a_before=before, blocks=blocks,
        b_after=probe(unchanged, B, original=True),
        a_return_zero=probe(unchanged, A, original=True))
    fresh = e.Agent("local", seed + 17)
    fb = run(fresh, B, seed + 400, N_B, original=True)
    result["fresh_b"] = dict(blocks=fb, b_after=probe(fresh, B, original=True))
    return result


def summarize(rows):
    def metrics(v):
        blocks = v["blocks"]
        target = next(((i+1)*100 for i,b in enumerate(blocks)
                       if b["reward"]/b["n"] >= 0.75), None)
        return dict(early_auc=sum(b["reward"] for b in blocks[:3])/300,
                    total_auc=sum(b["reward"] for b in blocks)/N_B,
                    time_to_target=target)
    keys = list(rows[0]["conditions"]) + ["unchanged_e020", "fresh_b"]
    out = {}
    for key in keys:
        vals = [r["conditions"][key] if key in r["conditions"] else r[key] for r in rows]
        per = [metrics(v) for v in vals]
        out[key] = dict(early_auc=sum(v["early_auc"] for v in per)/len(per),
                        total_auc=sum(v["total_auc"] for v in per)/len(per),
                        time_to_target=[v["time_to_target"] for v in per],
                        frozen_b=sum(v["b_after"]["success"] for v in vals)/len(vals))
        for phase in ("a_before", "b_before", "a_return_zero"):
            if phase in vals[0]:
                out[key][phase] = sum(v[phase]["success"] for v in vals)/len(vals)
    def contrast(terms):
        values = [sum(weight * metrics(r["conditions"][key])["early_auc"]
                      for key, weight in terms) for r in rows]
        return e.paired(values)
    out["early_auc_contrasts"] = dict(
        cue_retained=contrast([("cue1_reset0",1),("cue0_reset0",-1)]),
        reset_constant=contrast([("cue0_reset1",1),("cue0_reset0",-1)]),
        interaction=contrast([("cue1_reset1",1),("cue1_reset0",-1),
                              ("cue0_reset1",-1),("cue0_reset0",1)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    rows = [life(s) for s in SEEDS]
    result = dict(seeds=SEEDS, lives=rows, summary=summarize(rows),
        resources=dict(cpu_seconds=time.process_time()-cpu,
                       wall_seconds=time.perf_counter()-start,
                       peak_rss_bytes=e.peak_rss(), energy="NOT_MEASURED"))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["summary"], sort_keys=True))
    print(json.dumps(result["resources"], sort_keys=True))


if __name__ == "__main__":
    main()
