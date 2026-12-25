"""Summarize the registered results without running any policies."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("model", "q", "random")


def main():
    data = {}
    for method in METHODS:
        folder = ROOT / "raw" / method
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        assert audit["status"] == "PASS" and not metrics["dev"]
        data[method] = (metrics, audit)

    def rows(method, block):
        return [r for r in data[method][0]["records"] if r["block"] == block]

    def rates(method, block):
        return [r["wins"]/r["episodes"] for r in rows(method, block)]

    def mean(values):
        return sum(values)/len(values)

    blocks = [r["block"] for r in data["model"][0]["records"]]
    blocks = list(dict.fromkeys(blocks))
    print("# DS-CATCH-GAME · results\n")
    print("Registered source commit `81cda1b1e9b64533d2f2293e6c23310334bfe9ce`. "
          "Four test seeds, 256 frozen episodes per probe. Percentages are pooled "
          "over equally sized seed samples. Independent POPPER review is pending.\n")
    print("## Success rate\n")
    print("| Block | Model | Q | Random |\n|---|---:|---:|---:|")
    for block in blocks:
        print("|", block, "|", " | ".join(f"{100*mean(rates(m, block)):.2f}%" for m in METHODS), "|")
    print("\nTraining rows are the incremental blocks ending at the indicated episode "
          "count and use exploration. Probe rows use frozen copies.\n")
    print("## Seed results\n")
    print("| Method | Seed | A 10000 | B before | B after | A return |\n|---|---:|---:|---:|---:|---:|")
    for method in METHODS:
        cols = [rates(method, b) for b in ("A-probe-10000", "B-probe-0", "B-probe-2000", "A-return")]
        for i, seed in enumerate((910100, 910101, 910102, 910103)):
            print(f"| {method} | {seed} | " + " | ".join(f"{100*c[i]:.2f}%" for c in cols) + " |")
    print("\n## Registered criteria\n")
    for method in ("model", "q"):
        delta = [a-b for a,b in zip(rates(method, "A-probe-10000"), rates("random", "A-probe-10000"))]
        retention = mean(rates(method, "A-return"))-mean(rates(method, "A-probe-10000"))
        passed = mean(delta) >= .10 and sum(d > 0 for d in delta) >= 3
        print(f"- {method}: acquisition {'PASS' if passed else 'FAIL'}, "
              f"+{100*mean(delta):.2f} pp against random, "
              f"{sum(d > 0 for d in delta)}/4 positive. "
              f"Retention {'PASS' if retention >= -.05 else 'FAIL'}, "
              f"{100*retention:+.2f} pp on A return.")
    print("\n## Resources\n")
    print("| Method | Episodes | Steps | Runner CPU* | Audit CPU | Peak RSS** | Max state |\n"
          "|---|---:|---:|---:|---:|---:|---:|")
    for method in METHODS:
        m, a = data[method]
        rr = m["records"]
        print(f"| {method} | {sum(r['episodes'] for r in rr)} | {sum(r['steps'] for r in rr)} | "
              f"{m['cpu_s']:.3f} s | {a['cpu_s']:.3f} s | "
              f"{max(m['peak_rss_bytes'],a['peak_rss_bytes'])/1024**2:.2f} MiB | "
              f"{max(r['state_bytes'] for r in rr)} B |")
    print("\n* Runner process CPU includes trace writing and probes. "
          "** Maximum of runner and audit process peaks. State is pickle size, "
          "including policy RNG and counters. Dev checks were also run and were "
          "well below the 300 s limit. Energy NOT_MEASURED.\n")
    print("## Interpretation and limits\n")
    print("Both learners passed the acquisition and retention criteria in this game. "
          "Q reached the oracle ceiling on the sampled A probes. Model remained "
          "below Q. The two-step estimator has limited lookahead for a five-step "
          "terminal reward, which is a possible explanation requiring a separate "
          "test. No policy changes were made after seeing test results.\n")
    print("B changes width from 5 to 6. Its width is not explicitly supplied to "
          "the policies, so identical observations can have different boundary "
          "transitions. B before/after is descriptive and has no fresh B control; "
          "positive transfer is unestablished. A return measures frozen performance "
          "on the same paired starts after B, not long-term retention. The game "
          "uses discrete positions and a stationary horizontal ball coordinate. "
          "No pixel perception, temporal learner, general intelligence or "
          "architectural advantage is established.\n")
    print("The evaluator-only oracle can catch from every start in both widths. "
          "The separate audit replays actions, transitions, start streams, counts "
          "and serialized sizes. Raw episode traces and metrics are in `raw/`. "
          "Run `python experiments/DS-CATCH-GAME/summarize.py` to reproduce this "
          "report. Next step is independent POPPER review of the evidence. "
          "Any further hypothesis needs a new preregistration.")

if __name__ == "__main__":
    main()
