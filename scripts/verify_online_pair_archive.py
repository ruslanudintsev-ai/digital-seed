"""Verify the public v5 evidence without running learners or loading checkpoints.

Requires NumPy. All hashes of released files refer to their original bytes.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/DS-ONLINE-PAIR"
EVIDENCE = HERE / "evidence"
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def close(actual, expected, label):
    require(np.allclose(actual, expected, rtol=0, atol=TOL), label)


def ba(y, prediction):
    require(y.shape == prediction.shape and np.isin(y, [-1, 1]).all()
            and np.isin(prediction, [-1, 1]).all(), "invalid labels")
    require(np.any(y == 1) and np.any(y == -1), "missing class")
    return float(((prediction[y == 1] == 1).mean()
                  + (prediction[y == -1] == -1).mean()) * 0.5)


def interval(delta, indices, alpha):
    return np.quantile(np.asarray(delta)[indices].mean(axis=1),
                       [alpha / 2, 1 - alpha / 2])


def verify_files(here=HERE):
    manifest = read(here / "evidence-manifest.json")["sha256"]
    released = dict((name, sha) for name, sha in re.findall(
        r"^RELEASE ([\w/.-]+) ([0-9a-f]{64})$",
        (here / "POPPER.md").read_text(encoding="utf-8"), re.M))
    require(manifest and manifest == released, "release list mismatch")
    evidence = here / "evidence"
    actual = {p.relative_to(evidence).as_posix() for p in evidence.rglob("*") if p.is_file()}
    require(actual == set(manifest), "evidence inventory mismatch")
    for name, sha in manifest.items():
        require(not name.startswith("/") and ".." not in Path(name).parts
                and name.endswith((".json", ".npz")), "unsafe release name")
        path = evidence / name
        require(path.resolve().is_relative_to(evidence.resolve()), "unsafe release path")
        require(digest(path.read_bytes()) == sha, "evidence hash: " + name)
        if name.endswith(".npz"):
            with np.load(path, allow_pickle=False) as arrays:
                for key in arrays.files:
                    a = arrays[key]
                    require(a.dtype.kind in "biufc" and np.isfinite(a).all(),
                            "non-numeric or nonfinite array: " + name)
        else:
            read(path)
    reg = read(here / "registration.json")
    reg_sha = digest((here / "registration.json").read_bytes().replace(b"\r\n", b"\n"))
    require(reg_sha == "6c2056d67d9b90d21e01ccf4ebdd2463ebf4627568cfee43e1587711c825855f",
            "registration identity")
    for section, base in (("local", here), ("historical", ROOT), ("protocols", ROOT)):
        for name, sha in reg["manifest"][section].items():
            require(digest((base / name).read_bytes().replace(b"\r\n", b"\n")) == sha,
                    "frozen source hash: " + name)
    out = evidence
    gate, dev, test, report = (read(out / (name + ".json"))
                              for name in ("gate", "dev_receipt", "test_receipt", "report"))
    require(all(x["registration"] == reg_sha for x in (gate, dev, test, report)),
            "receipt registration")
    require(gate["decision"] == "PASS" and gate["dev_receipt"] ==
            digest((out / "dev_receipt.json").read_bytes().replace(b"\r\n", b"\n")),
            "DEV gate linkage (normalized LF)")
    for phase, receipt in (("dev", dev), ("test", test)):
        seeds = reg[phase + "_seeds"]
        require([r["seed"] for r in receipt["records"]] == seeds, "receipt seeds")
        for seed in seeds:
            complete = read(out / phase / str(seed) / "complete.json")
            require(complete == {"registration": reg_sha, "seed": seed, "n": 10000},
                    "completion receipt")
    return reg, report


def verify_metrics(reg, report):
    seeds = reg["test_seeds"]
    idx = np.random.default_rng(9619925).integers(len(seeds), size=(10000, len(seeds)))
    scores = {}
    online = {}
    diagnostics = {}
    progress_rows = []
    methods = None
    for seed in seeds:
        folder = EVIDENCE / "test" / str(seed)
        progress = read(folder / "progress.json")
        progress_rows.append(progress)
        if methods is None:
            methods = progress["methods"]
        require(progress["methods"] == methods, "method order")
        with np.load(folder / "raw.npz", allow_pickle=False) as z:
            for point in (100, 10000):
                for view in ("b", "m"):
                    for diag in ("u", "scaled", "scaled_u"):
                        method = f"r6cum_{view}_{diag}"
                        key = f"{point}_combination_{method}"
                        diagnostics.setdefault(key, []).append(
                            ba(z[f"{point}_combination_y"], z[f"{point}_combination_{method}"]))
            for key in report["scores"]:
                point, probe, method = key.split("_", 2)
                value = ba(z[f"{point}_{probe}_y"], z[f"{point}_{probe}_{method}"])
                scores.setdefault(key, []).append(value)
            for j, method in enumerate(methods):
                y, pred = z["online_y"], z["online_pred"][:, j]
                values = [ba(y[a:b], pred[a:b]) for a, b in
                          ((0, 100), (100, 300), (300, 1000), (1000, 5000),
                           (5000, 10000), (0, 10000))]
                online.setdefault(method, []).append(values)
    require(len(scores) == 304 and len(methods) == 16, "score coverage")
    for key, values in scores.items():
        close(values, report["scores"][key], "BA " + key)
    require(set(online) == set(report["prequential"]), "prequential coverage")
    for method, values in online.items():
        close(values, report["prequential"][method], "prequential " + method)

    def score(point, probe, method):
        key = f"{point}_{probe}_{method}"
        return np.asarray(scores[key] if key in scores else diagnostics[key])

    def check_contrast(row, d, alpha=.05):
        close(d, row["world_differences"], "contrast differences")
        close(d.mean(), row["mean"], "contrast mean")
        close(interval(d, idx, alpha), row["interval"], "contrast CI")

    for view in ("b", "m"):
        for point in (100, 10000):
            d = (score(point, "combination", "r6cum_" + view)
                 - score(point, "combination", "rawcum_" + view))
            row = report["primary"][f"{view}_{point}"]
            close(d, row["world_differences"], "primary differences")
            close(d.mean(), row["mean"], "primary mean")
            close(interval(d, idx, .0125), row["interval"], "primary CI")
            close(interval(d, idx, .05), row["ordinary_95"], "primary 95% CI")
            require(row["supported"] == bool(d.mean() >= .01 and interval(d, idx, .0125)[0] > 0),
                    "primary decision")
            secondary = report["secondary"]
            for left, right in (("r6native", "r6cum"), ("rawres", "rawcum")):
                check_contrast(secondary[f"{left}-{right}_{view}_{point}"],
                               score(point, "combination", left + "_" + view)
                               - score(point, "combination", right + "_" + view))
            for diag in ("u", "scaled", "scaled_u"):
                check_contrast(secondary[f"{diag}-{view}-{point}"],
                               score(point, "combination", f"r6cum_{view}_{diag}")
                               - score(point, "combination", f"r6cum_{view}"))
    for point in (100, 10000):
        secondary = report["secondary"]
        s = lambda method: score(point, "combination", method)
        b, m, half = s("rawcum_b"), s("rawcum_m"), s("rawcum_half")
        row = secondary[f"m-half_{point}"]
        check_contrast(row, m - half, .025)
        ci = interval(m - half, idx, .025)
        require(row["equivalent"] == bool(ci[0] > -.01 and ci[1] < .01), "equivalence")
        for key, d in (("half-b", half - b), ("m-b", m - b),
                       ("gain_b-minus-m", (s("r6cum_b") - b) - (s("r6cum_m") - m))):
            check_contrast(secondary[f"{key}_{point}"], d)
        for net in ("gru", "transformer"):
            for left, right in (("ab", "mm"), ("mm", "bb")):
                check_contrast(secondary[f"{net}_{left}-{right}_{point}"],
                               s(f"{net}_{left}") - s(f"{net}_{right}"))
    for method in methods:
        for probe, point in (("k1", 100), ("k2", 300)):
            start = score(point, probe, method)
            d = score(10000, probe, method) - start
            row = report["retention"][method][probe]
            close(start, row["initial"], "retention initial")
            close(d, row["world_differences"], "retention differences")
            close(d.mean(), row["mean"], "retention mean")
            close(interval(d, idx, .05), row["interval"], "retention CI")
            require(row["losses_over_5pp"] == int((d < -.05).sum())
                    and row["guard_pass"] == bool(np.all(d >= -.05)), "retention guard")
        quality = report["quality_cost"][method]
        reached = 0
        points = (100, 300, 1000, 5000, 10000)
        for i, progress in enumerate(progress_rows):
            values = [score(p, "combination", method)[i] for p in points]
            costs = [progress["quality_costs_cpu_wall_s"][str(p)][method] for p in points]
            first = next((j for j in range(4) if min(values[j:j+2]) >= .90), None)
            row = quality["worlds"][i]
            require(row["censored"] == (first is None), "quality censoring")
            if first is None:
                require(row["point"] is None, "censored point")
                close(costs[-1], row["cost"], "censored cost")
            else:
                reached += 1
                require(row["point"] == points[first] and row["confirmed_at"] == points[first+1],
                        "quality point")
                close(costs[first+1], row["cost"], "quality cost")
        close(reached / len(seeds), quality["reached_fraction"], "quality fraction")
    for method, row in report["paired_quality_cost"].items():
        left = report["quality_cost"][method]["worlds"]
        right = report["quality_cost"][row["reference"]]["worlds"]
        for a, b, ratio in zip(left, right, row["world_ratios"]):
            if a["censored"] or b["censored"] or min(b["cost"]) <= 0:
                require(ratio is None, "censored ratio")
            else:
                close(np.asarray(a["cost"]) / b["cost"], ratio, "paired cost ratio")
    require(report["energy"] == "NOT_MEASURED", "energy status")


def main():
    reg, report = verify_files()
    verify_metrics(reg, report)
    print("PASS: 45 release hashes, frozen sources, receipts, 304 BA rows, "
          "contrasts/CIs, retention, prequential scores and quality costs. "
          "TEST approval remains unverified.")


if __name__ == "__main__":
    main()
