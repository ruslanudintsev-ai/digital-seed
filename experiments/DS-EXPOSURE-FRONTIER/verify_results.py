"""Post-run integrity check of saved results only. Does not train or open new worlds."""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE/"results"
METHODS = ("r6", "ridge", "gru", "transformer")
PROBES = ("combination", "primitive", "k1", "k2")


def key(row):
    return tuple((int(s), int(i)) for s, i in row if s >= 0)


def residue(seed, k):
    b = json.dumps([seed, [list(p) for p in k]], separators=(",", ":")).encode("ascii")
    return int.from_bytes(hashlib.sha256(b).digest(), "big") % 10


def main():
    start = time.perf_counter()
    summary = json.loads((ROOT/"summary.json").read_text(encoding="utf8"))
    decision = json.loads((ROOT/"decision.json").read_text(encoding="utf8"))
    checks, details = [], {}
    for group in ("dev", "test"):
        files = sorted((ROOT/group).glob("[0-9]*.json"))
        assert len(files) == (4 if group == "dev" else 8)
        allmeta = []
        for path in files:
            meta = json.loads(path.read_text(encoding="utf8"))
            raw = path.with_suffix(".npz")
            h = hashlib.sha256(raw.read_bytes()).hexdigest()
            assert h == meta["raw_sha256"]
            if group == "dev":
                assert h == decision["dev_raw_sha256"][str(meta["seed"])]
            assert meta["position"] == decision["horizon"] == 10000
            assert meta["validation"]["10000"]["updates"] == "PASS"
            with np.load(raw, allow_pickle=False) as d:
                assert np.array_equal(d["y"], np.where(d["margin"] >= 0, 1, -1))
                assert np.array_equal(d["keys"][:1000, 0], d["keys"][:1000, 1])
                assert np.array_equal(d["pred"][:1000, 0], d["pred"][:1000, 1])
                keys = [[key(row) for row in d["keys"][:, a]] for a in range(2)]
                allowed = set(keys[0][300:1000])
                assert set(keys[1][1000:]) <= allowed
                for k in set(keys[0]) | set(keys[1]):
                    assert all(0 <= s < 3 and 0 <= i < 96 for s, i in k)
                    assert len(k) == 1 or residue(meta["seed"], k) < 8
                for row in d["probe_combination_keys"]:
                    assert residue(meta["seed"], key(row)) == (8 if group == "dev" else 9)
                lo, hi = (96, 112) if group == "dev" else (112, 128)
                assert all(lo <= i < hi for row in d["probe_primitive_keys"] for _, i in key(row))
                for rec in meta["records"]:
                    t = rec["point"]
                    for arm in range(2):
                        for m in METHODS:
                            for p in PROBES:
                                y = d["probe_"+p+"_y"]
                                pred = d[f"p_{t}_{arm}_{m}_{p}"]
                                assert all(np.any(y == c) for c in (-1, 1))
                                ba = sum(np.mean(pred[y == c] == c) for c in (-1, 1))/2
                                assert abs(ba-rec["balanced"][f"{arm}/{m}/{p}"]) < 1e-12
                                ix = summary[group]["world_seeds"].index(meta["seed"])
                                assert abs(ba-summary[group]["scores"][f"{t}/{arm}/{m}/{p}"]["worlds"][ix]) < 1e-12
                prefix = next(r for r in meta["records"] if r["point"] == 1000)
                assert prefix["stream_sha256"][0] == prefix["stream_sha256"][1]
            checks.append({"group": group, "seed": meta["seed"], "raw_sha256": h, "status": "PASS"})
            allmeta.append(meta)
        if group == "test":
            for arm in range(2):
                for j, m in enumerate(METHODS):
                    rec = [a["records"][-1] for a in allmeta]
                    cp = [np.array(r["method_cpu_s"])[arm, j].sum() for r in rec]
                    wp = [np.array(r["method_wall_s"])[arm, j].sum() for r in rec]
                    lat = [np.array(r["p95_latency_ns"])[arm, j]/1e6 for r in rec]
                    sizes = [a["records"][-1]["method_state_bytes"][arm][m] for a in allmeta]
                    details[f"{arm}/{m}"] = {"cpu_s": float(np.mean(cp)), "wall_s": float(np.mean(wp)),
                        "p95_predict_update_ms": np.mean(lat, axis=0).tolist(),
                        "state_bytes": float(np.mean(sizes)),
                        "gain_1k_10k": summary[group]["gains"][f"1000-10000/{arm}/{m}/combination"]["mean"],
                        "retention_k1": summary[group]["retention_change"][f"10000/{arm}/{m}/k1"]["mean"],
                        "retention_k2": summary[group]["retention_change"][f"10000/{arm}/{m}/k2"]["mean"]}
            details["stream"] = {str(arm): {
                "unique_keys_mean": float(np.mean([a["records"][-1]["stats"][arm]["unique_keys"] for a in allmeta])),
                "positive_mean": float(np.mean([a["records"][-1]["stats"][arm]["positive"] for a in allmeta])),
                "abs_margin_mean": float(np.mean([a["records"][-1]["stats"][arm]["abs_margin_mean"] for a in allmeta]))
            } for arm in range(2)}
    result = {"scope": "Self-check of saved results, no training", "worlds": checks, "test_details": details,
              "cpu_s": time.process_time(), "wall_s": time.perf_counter()-start,
              "rss_bytes": psutil.Process().memory_info().rss}
    (ROOT/"integrity.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(json.dumps(details, indent=2))
    print("All saved world metrics and raw hashes verified.")


if __name__ == "__main__":
    main()
