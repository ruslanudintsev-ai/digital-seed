"""Post-run trace verification only. Replay recorded transitions without an environment."""
import argparse
import copy
import gzip
import json
import random
import time

from audit import metric_for
from learners import make_policy
from run import HERE, RECORD, dump
from world import seed_for


def verify(folder):
    rows = json.loads((folder / "lives.json").read_text(encoding="utf-8"))
    results = {(r["seed"], r["method"]): r["results"] for r in rows}
    with gzip.open(folder / "index.json.gz", "rt", encoding="utf-8") as f:
        index = json.load(f)
    totals, states, forced = {}, {}, {}
    with gzip.open(folder / "transitions.bin.gz", "rb") as f:
        for e in index:
            data = f.read(e["count"] * RECORD.size)
            seed, method, regime = (e[k] for k in ("seed", "method", "regime"))
            t = totals.setdefault(method, dict(episodes=0, steps=0, updates=0, lookups=0,
                                                 replay_cpu=0.0))
            t["episodes"] += e["count"]
            t["steps"] += 2 * e["count"]
            if method == "oracle":
                continue
            start = time.process_time()
            state = states.setdefault((seed, method, regime), {})
            name = e["stream"].split("/")
            def new():
                return make_policy(method, seed_for(seed, "policy"))
            if name[0] == "warm" and len(name) == 2 and name[1].startswith("phase"):
                key = "warm"
            elif name[0] == "unrelated" and name[1].startswith("history"):
                key = "history"
            elif name[0] == "warm" and name[1].startswith("pre_"):
                key = "warm"
            else:
                key = "/".join(name[:2])
                if key not in state:
                    if name[0] == "warm":
                        state[key] = copy.deepcopy(state["warm"])
                    elif name[0] == "unrelated":
                        state[key] = copy.deepcopy(state["history"])
                    else:
                        state[key] = new()
            if key not in state:
                state[key] = new()
            policy = state[key]
            if not e["learn"]:
                policy = copy.deepcopy(policy)
                policy.rng = random.Random(seed_for(seed, "probe-policy"))
            u0, l0 = policy.updates, policy.lookups
            if e["forced"]:
                group = e["stream"].split("train")[0] if "/train" in e["stream"] else e["stream"]
                fk = (seed, method, regime, group)
                if fk not in forced:
                    forced[fk] = random.Random(seed_for(seed, "actions:" + e["order"]))
                rng = forced[fk]
            for s, a, r, m, b, t_reward in RECORD.iter_unpack(data):
                chosen = rng.randrange(2) if e["forced"] else policy.act(s, e["learn"])
                assert chosen == a, (seed, method, regime, e["stream"], "first")
                if e["learn"]:
                    policy.observe(s, a, r, m)
                chosen = rng.randrange(2) if e["forced"] else policy.act(m, e["learn"])
                assert chosen == b, (seed, method, regime, e["stream"], "second")
                if e["learn"]:
                    policy.observe(m, b, t_reward, None)
            updates, lookups = policy.updates-u0, policy.lookups-l0
            metric = metric_for(results[(seed, method)], e)
            if metric is not None:
                assert (updates, lookups) == (metric["updates"], metric["lookups"])
            t["updates"] += updates
            t["lookups"] += lookups
            t["replay_cpu"] += time.process_time()-start
    return dict(status="PASS", totals=totals,
                note="Offline replay of recorded observations; no new environment interactions.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("dev", "test"))
    folder = HERE / ap.parse_args().split
    dump(folder / "action-verification.json", verify(folder))
