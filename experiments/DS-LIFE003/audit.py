"""Verify recorded transitions, ordering, matched streams and reported scores."""
import argparse
import gzip
import hashlib
import json

from run import HERE, RECORD
from world import World, Stream, seed_for


def metric_for(results, meta):
    if meta["method"] == "oracle":
        return results[meta["phase"]]
    name = meta["stream"].split("/")
    r = results[meta["regime"]]
    if name[0] == "unrelated" and name[1].startswith("history"):
        return None
    if len(name) == 2:
        return r[name[1]]
    if name[1].startswith("pre_"):
        return r[name[1]]
    return r[name[0]+"_"+name[1]][name[2]]


def audit(folder):
    rows = json.loads((folder / "lives.json").read_text(encoding="utf-8"))
    results = {(r["seed"], r["method"]): r["results"] for r in rows}
    with gzip.open(folder / "index.json.gz", "rt", encoding="utf-8") as f:
        index = json.load(f)
    worlds, streams, common = {}, {}, {}
    count = offset = 0
    with gzip.open(folder / "transitions.bin.gz", "rb") as f:
        for entry in index:
            seed, method, regime = (entry[k] for k in ("seed", "method", "regime"))
            if seed not in worlds:
                w = World(seed)
                worlds[seed] = (w, World(seed_for(seed, "unrelated-world"), w.symbols))
            w = worlds[seed][int(entry["stream"].startswith("unrelated/history"))]
            assert entry["offset"] == offset
            data = f.read(entry["count"] * RECORD.size)
            assert hashlib.sha256(data).hexdigest() == entry["sha256"]
            assert len(data) == entry["count"] * RECORD.size
            offset += len(data)
            name = entry["stream"]
            group = name.split("train")[0] if "/train" in name else name
            key = (seed, method, regime, group)
            if key not in streams:
                streams[key] = Stream(w, entry["phase"], seed, entry["order"])
            stream = streams[key]
            rewards = paths = 0
            for s, a, r, m, b, t in RECORD.iter_unpack(data):
                assert s == stream.next()
                assert w.transition(entry["phase"], s, a) == (m, r)
                assert w.transition(entry["phase"], m, b) == (None, t)
                rewards += t
                paths += w.good_path(entry["phase"], s, a)
                count += 1
            metric = metric_for(results[(seed, method)], entry)
            if metric is not None:
                assert metric["n"] == entry["count"]
                assert metric["reward"] == rewards / entry["count"]
                assert metric["path"] == paths / entry["count"]
            if regime == "common" and entry["forced"]:
                k = (seed, name)
                if k in common:
                    assert common[k] == entry["sha256"], ("unmatched", k)
                else:
                    common[k] = entry["sha256"]
    return dict(episodes=count, streams=len(index), bytes=offset, status="PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("dev", "test"))
    print(json.dumps(audit(HERE / ap.parse_args().split), indent=2))
