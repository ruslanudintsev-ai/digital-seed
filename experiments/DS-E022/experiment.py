"""DS-E022: preregistered isolated exploration allocation experiment."""
import argparse
import copy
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
SEEDS = tuple(range(160000, 160008))


def mixture(p, eps):
    return (1-eps)*p + eps/2


def score(b, p, eps):
    m = mixture(p, eps)
    return (b-m)*(1-eps)*p*(1-p)/(m*(1-m))


def gradient_test():
    for w in (-5.9, -2., 0., 1.7, 5.9):
        for eps in (0.05, 0.2, 0.35):
            for b in (0, 1):
                def logprob(z):
                    m = mixture(1/(1+math.exp(-z)), eps)
                    return math.log(m if b else 1-m)
                h = 1e-5
                numerical = (logprob(w+h)-logprob(w-h))/(2*h)
                analytic = score(b, 1/(1+math.exp(-w)), eps)
                assert abs(numerical-analytic) < 1e-8, (w, eps, b)
                p = 1/(1+math.exp(-w))
                m = mixture(p, eps)
                assert abs((1-m)*score(0,p,eps)+m*score(1,p,eps)) < 1e-12
    for high in (False, True):
        pair = (0.35, 0.05) if high else (0.05, 0.35)
        assert abs(sum(pair)-0.4) < 1e-12


class Mixed:
    def __init__(self, base, adaptive):
        self.agent = copy.deepcopy(base)
        self.adaptive = adaptive
        self.pred = 0.5
        self.error = 0.0
        self.count = 0
        self.pair = (0.2, 0.2)

    def epsilon(self):
        if self.count % 2 == 0:
            self.pair = ((0.35, 0.05) if self.error >= 0.4 else (0.05, 0.35)) if self.adaptive else (0.2, 0.2)
        return self.pair[self.count % 2]

    def step(self, world):
        a = self.agent
        eps = self.epsilon()
        x = world.start()
        p = a.probability(x)
        first = int(a.rng.random() < p)
        y = world.act(first)
        q = a.probability(y)
        probe = a.rng.random() < eps
        u = a.rng.random()
        second = int(u < (0.5 if probe else q))
        reward, _ = world.act(second)
        # Both scores are computed at the pre-update parameters.
        updates = ((x, first-p), (y, score(second, q, eps)))
        for i, grad in updates:
            a.w[i] = max(-6., min(6., a.w[i] + 0.12*(reward-0.5)*grad))
        a.episodes += 1
        self.error = 0.9*self.error + 0.1*abs(reward-self.pred)
        self.pred = 0.9*self.pred + 0.1*reward
        self.count += 1
        return reward, int(probe), eps

    def state(self):
        return dict(agent=self.agent.state(), adaptive=self.adaptive, pred=self.pred,
                    error=self.error, count=self.count, pair=self.pair)


def frozen(agent, rule, eps=0.0):
    # Evaluator only. Uniform c and exact expectation over both actions.
    f,h,g = rule
    stochastic = greedy = 0.0
    for c in (0, 1):
        first = c ^ h ^ f
        p = agent.probability(c)
        y = 2 + 2*c + (c ^ h)
        q = agent.probability(y)
        correct = (c ^ h) ^ g
        stochastic += (p if first else 1-p) * (mixture(q,eps) if correct else 1-mixture(q,eps))/2
        gf = 0.5 if p == 0.5 else float(int(p > 0.5) == first)
        gs = 0.5 if q == 0.5 else float(int(q > 0.5) == correct)
        greedy += gf*gs/2
    return dict(stochastic=stochastic, greedy=greedy)


def run(obj, rule, seed, n, mode):
    world = e.World(rule, seed)
    blocks = []
    for t in range(n):
        if t % 100 == 0:
            blocks.append(dict(n=0, reward=0., probes=0, expected_probes=0.))
        if mode == "mixed":
            r, probe, eps = obj.step(world)
        elif mode == "uniform":
            x = world.start()
            world.act(obj.randrange(2))
            r, _ = world.act(obj.randrange(2))
            probe, eps = 0, 0.
        else:
            r, _ = e.episode(obj, world)
            probe, eps = 0, 0.
        v = blocks[-1]
        v["n"] += 1
        v["reward"] += r
        v["probes"] += probe
        v["expected_probes"] += eps
    return blocks


def snapshot(obj, rule, mode):
    if mode == "uniform":
        return dict(stochastic=0.25, greedy=None)
    agent = obj.agent if mode == "mixed" else obj
    raw = obj.state()
    before = e.digest(raw)
    result = dict(policy=frozen(agent, rule),
                  behavior=frozen(agent, rule, 0.2 if mode == "mixed" else 0.0),
                  state_bytes=len(e.encode(raw).encode("utf-8")))
    assert before == e.digest(obj.state())
    return result


def life(seed):
    A, B, _ = e.rules(seed)
    base = e.Agent("local", seed+17)
    acquisition = run(base, A, seed+100, 2000, "ordinary")
    out = dict(seed=seed, acquisition=acquisition, conditions={})
    for name in ("fixed", "adaptive", "ordinary", "fresh_fixed", "fresh_ordinary", "uniform"):
        if name in ("fixed", "adaptive", "fresh_fixed"):
            initial = e.Agent("local", seed+17) if name == "fresh_fixed" else base
            obj = Mixed(initial, name == "adaptive")
            mode = "mixed"
        elif name == "uniform":
            obj, mode = random.Random(seed+17), "uniform"
        else:
            obj = e.Agent("local", seed+17) if name == "fresh_ordinary" else copy.deepcopy(base)
            mode = "ordinary"
        row = dict()
        if name in ("fixed", "adaptive", "ordinary"):
            row["a_before"] = snapshot(obj, A, mode)
        row["b_before"] = snapshot(obj, B, mode)
        row["blocks"] = run(obj, B, seed+400, 1000, mode)
        row["b_after"] = snapshot(obj, B, mode)
        if name in ("fixed", "adaptive", "ordinary"):
            row["a_return_zero"] = snapshot(obj, A, mode)
            row["recovery"] = run(obj, A, seed+700, 500, mode)
            row["a_recovered"] = snapshot(obj, A, mode)
        out["conditions"][name] = row
    for name in ("fixed", "adaptive", "fresh_fixed"):
        blocks = out["conditions"][name]["blocks"]
        assert all(abs(b["expected_probes"]-20.) < 1e-9 for b in blocks)
    return out


def summarize(rows):
    names = rows[0]["conditions"]
    def metrics(v):
        b = v["blocks"]
        m = dict(early_auc=sum(x["reward"] for x in b[:3])/300,
                 total_auc=sum(x["reward"] for x in b)/1000,
                 probes=sum(x["probes"] for x in b),
                 expected_probes=sum(x["expected_probes"] for x in b))
        for key in ("b_after", "a_before", "a_return_zero", "a_recovered"):
            if key in v:
                for metric in ("stochastic", "greedy"):
                    z = v[key].get("policy", v[key]).get(metric)
                    if z is not None:
                        m[key+"_"+metric] = z
        return m
    per = {name: [metrics(r["conditions"][name]) for r in rows] for name in names}
    means = {name: {k: sum(v[k] for v in vals)/len(vals) for k in vals[0]}
             for name, vals in per.items()}
    def contrast(a,b,key):
        return e.paired([x[key]-y[key] for x,y in zip(per[a],per[b])])
    early = contrast("adaptive","fixed","early_auc")
    retention = contrast("adaptive","fixed","a_return_zero_stochastic")
    gates = dict(early=early["mean"] >= 0.05,
                 majority=sum(x > 0 for x in early["by_life"]) > len(rows)/2,
                 retention=retention["mean"] >= -0.02)
    return dict(means=means, early_adaptive_fixed=early,
                retention_adaptive_fixed=retention, gates=gates,
                pass_all=all(gates.values()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.self_test:
        gradient_test()
        print("PASS gradient and pair budget")
        return
    if not args.out:
        p.error("--out required")
    gradient_test()
    start, cpu = time.perf_counter(), time.process_time()
    rows = [life(s) for s in SEEDS]
    summary = summarize(rows)
    result = dict(seeds=SEEDS, lives=rows, summary=summary,
                  resources=dict(cpu_seconds=time.process_time()-cpu,
                                 wall_seconds=time.perf_counter()-start,
                                 peak_rss_bytes=e.peak_rss(), energy="NOT_MEASURED"))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps(dict(summary=summary, resources=result["resources"]), sort_keys=True))


if __name__ == "__main__":
    main()
