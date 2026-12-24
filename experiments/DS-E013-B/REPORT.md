# DS-E013-B — capture by already stabilized branches

160 new-seed experiments, 20 per family/condition, A/B/A x 25,500 observations = 12.24M samples. Same E013-A fixed parameters, four branches, 16 weights, no context labels. Compare raw-drive winner, winner restricted to eta>=1e-12, restricted winner skipping already recognized inputs (max response>.5), and random eligible winner. These are routing diagnostics, not biological learning rules. Equality between instrumented raw winner and original E013-A update verified at all 120 raw-winner blocks within 1e-12. Counts reconcile with input totals; all finite. Initial capture separately measures frozen-winner fraction on B stream using post-A weights without updating them.

At B onset, a frozen raw winner captures 31.19% of joint observations on disjoint B and 100% on overlapping B (60.08% of overlapping single observations). By end of B training, raw-winner frozen fraction across B block 91.93% / 94.17% respectively for joint observations. The latter includes branches that stabilize during B, so is not solely old-memory capture. The overlap onset test isolates old stabilization before learning. Old A remains ~99.57% across B and return A. This is primarily a routing/selectivity problem in this model, not evidence of old-memory loss.

| Algorithm, overlap | A response | B response | Mean unrelated false positives | Free branches after A |
|---|---:|---:|---:|---:|
| Raw winner | 99.57% | 80.05% | 24.18% | 1.9/4 |
| Eligible winner | 99.85% | 35.66% | 18.92% | 0/4 |
| Eligible, skip recognized | 100% | 100% | 76.32% | 4/4 |
| Random eligible | 99.82% | 0% | 0% | 0/4 |

Raw disjoint 12/20 passes 90/10 network criterion, 13/20 strict distinct-branch criterion; overlap 0/20 both criteria. All three new variants fail both criteria on both families. Excluding frozen branches during A exhausts all capacity on A; skipping recognized events causes early gating at .5 (below annealing threshold .7), and false positives remain high. Therefore simply excluding frozen branches is not a solution. Context is not a category label available to the system. Next investigate published voltage-dependent branch competition and synaptic depression/stabilization rather than further adjusting hard routing thresholds. No adopted architecture or novelty claim.

Run sequentially `python experiments/DS-E013-B/branch-capture.py experiments/DS-E013-B/branch-capture.json` and `python experiments/DS-E013-B/initial-capture.py` from repository root. JSON includes branch weight changes, selection/skip counts and per-seed responses.
