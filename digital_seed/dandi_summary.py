"""Summarize frozen DANDI manifests; never score a holdout or fit a model.

Exploratory units remain provisional until confirmed by the archive authors.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics

GROUPS = ("infant", "early_childhood", "late_childhood", "adolescence",
          "young_adulthood", "middle_adulthood", "late_adulthood", "unknown")

def age_group(age):
    if not isinstance(age, str):
        return "unknown"
    # ISO duration as stored by this archive: P<number>Y/M/D.
    match = re.fullmatch(r"P(?:(\d+(?:\.\d+)?)Y)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)D)?", age)
    if not match or not any(match.groups()):
        return "unknown"
    y, m, d = (float(x or 0) for x in match.groups())
    years = y + m / 12 + d / 365.25
    return GROUPS[sum(years >= cutoff for cutoff in (1, 7, 13, 20, 40, 60))]

def finite(values):
    return [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]

def mean(values):
    valid = finite(values)
    return statistics.mean(valid) if valid else None

def quantile(values, p):
    v = sorted(values)
    x = (len(v) - 1) * p
    i = math.floor(x)
    return v[i] + (v[min(i + 1, len(v)-1)] - v[i]) * (x-i)

def describe(values):
    v = finite(values)
    if not v:
        return {"n": 0}
    return dict(n=len(v), mean=statistics.mean(v),
                sd=statistics.stdev(v) if len(v)>1 else None,
                median=statistics.median(v), q05=quantile(v, .05),
                q25=quantile(v, .25), q75=quantile(v, .75), q95=quantile(v, .95))

def cell_features(rows):
    """One record, one contribution per metric; no pooling of spikes across cells."""
    neg = [r for r in rows if r["amp_pA"] < 0]
    spiking = sorted([r for r in rows if r["amp_pA"] > 0 and r["count"] > 0], key=lambda r:r["amp_pA"])
    aps = [a for r in spiking for a in r.get("ap", [])]
    positive = [r for r in rows if r["amp_pA"] > 0]
    x = [r["amp_pA"] for r in positive]
    y = [1000*r["count"]/r["duration_ms"] for r in positive]
    slope = None
    if len(x) >= 2 and len(set(x)) >= 2:
        xm, ym = statistics.mean(x), statistics.mean(y)
        slope = sum((a-xm)*(b-ym) for a,b in zip(x,y))/sum((a-xm)**2 for a in x)
    return dict(baseline_mv=mean(r.get("baseline_mv") for r in rows),
                resistance_MOhm=mean(r.get("resistance_MOhm") for r in neg),
                tau_ms=mean(r.get("tau_ms") for r in neg),
                first_detected_step_pA=spiking[0]["amp_pA"] if spiking else None,
                peak_latency_ms=spiking[0].get("latency_ms") if spiking else None,
                ap_half_width_ms=mean(a.get("half_width") for a in aps),
                ap_amplitude_mv=mean(a.get("amplitude") for a in aps),
                ap_upstroke_mv_ms=mean(a.get("upstroke") for a in aps),
                ap_threshold_mv=mean(a.get("threshold") for a in aps),
                fi_slope_hz_pA=slope, adaptation_index=mean(r.get("adapt") for r in spiking))

def summarize(catalog, manifests):
    expected = {a["asset_id"]: a for a in catalog}
    if len(expected) != len(catalog):
        raise ValueError("duplicate catalog asset")
    seen = set()
    coverage = Counter()
    donors = defaultdict(set)
    units = Counter()
    anomalous = Counter()
    groups = defaultdict(list)
    dev_missing = Counter()
    for m in manifests:
        aid = m["asset_id"]
        if aid in seen or aid not in expected:
            raise ValueError("duplicate or unexpected manifest")
        a = expected[aid]
        if any(m[k] != a[k] for k in ("path", "size", "partition")):
            raise ValueError("manifest identity differs from frozen catalog")
        seen.add(aid)
        part = a["partition"]
        age = age_group(m.get("age"))
        donor = a["path"].split("/")[0]
        coverage[part,age] += 1
        donors[part,age].add(donor)
        for u in m["unit_metadata"]:
            key = (str(u["unit"]), float(u["conversion"]), float(u["offset"]))
            units[key] += 1
            if key == ("volts", 1e-12, 0.0):
                anomalous[part] += 1
        if part != "development":
            # Refuse accidental response leakage; only metadata used above.
            if "exploratory_features" in m:
                raise ValueError("non-development responses must not be present")
            continue
        rows = m.get("exploratory_features", [])
        if not rows:
            dev_missing[age] += 1
            continue
        groups[age].append((donor, cell_features(rows)))
    dev = {}
    for age, cells in sorted(groups.items()):
        metrics = {}
        for key in cells[0][1]:
            by_donor = defaultdict(list)
            for donor, f in cells:
                by_donor[donor].append(f[key])
            metrics[key] = dict(cell=describe(f[key] for _,f in cells),
                                donor_equal_weight=describe(mean(v) for v in by_donor.values()))
        dev[age] = dict(cells=len(cells), donors=len({d for d,_ in cells}), metrics=metrics)
    return dict(status="provisional_no_calibration", catalog_assets=len(expected), completed_assets=len(seen),
                expected_by_partition=dict(Counter(a["partition"] for a in catalog)),
                missing_assets=sorted(set(expected)-seen),
                coverage=[dict(partition=p,age_group=g,cells=n,donors=len(donors[p,g]))
                          for (p,g),n in sorted(coverage.items())],
                unit_metadata=[dict(unit=k[0],conversion=k[1],offset=k[2],sweeps=n)
                               for k,n in sorted(units.items())],
                suspicious_conversion_by_partition=dict(anomalous),
                development_no_accepted_sweeps=dict(dev_missing),
                development_exploratory=dev)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--catalog", type=Path, default=Path(__file__).resolve().parents[1]/"experiments/DS-B001/cohort-split.json")
    args=p.parse_args()
    catalog=json.loads(args.catalog.read_text(encoding="utf8"))["catalog"]
    manifests=[json.loads(f.read_text(encoding="utf8")) for f in sorted((args.directory/"features").glob("*.json"))]
    report=summarize(catalog,manifests)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")

if __name__=="__main__":
    main()
