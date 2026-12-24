# DS-E013-C — Does short-term synaptic depression resolve branch capture?

## Mechanism and scope

Tsodyks & Markram (1997), [PNAS 94, 719–723](https://doi.org/10.1073/pnas.94.2.719), Eq. 2 describes the peak response to successive presynaptic events. Fig. 1B gives U=0.67 and recovery time 800 ms, Fig. 1C U=0.55 and 450 ms. We reproduce the normalized recurrence: between events R approaches 1 exponentially; when an event arrives, the delivered amplitude is multiplied by R and R is then multiplied by (1-U). Six independent recurrence/steady-state/recovery checks passed. This is the instantaneous-current approximation, not a reproduction of the original voltage traces; source measurements are not human validation. Abbott et al. [Science 275, 220–224](https://doi.org/10.1126/science.275.5297.221) showed that depression can regulate input-specific gain.

Adaptation to E013-B: one event per present channel per presentation, same available resource for corresponding contacts on all four branches (identical presynaptic histories/parameters). Hypothetical fixed presentation intervals 50, 200, 1000 ms, not fitted to data. Long-term weights use the transmitted input in the unchanged ALL winner learning and response-dependent annealing rule. Resource passes continuously across blocks; it does not depend on A/B identity. Two additional diagnostic interventions start depression after A only (not candidate autonomous rules).

20 fresh seeds 630001–630020, 2 feature families, 9 conditions = 360 trajectories, 27,540,000 training observations. Each uses the same A/B/A protocol, 25,500 observations per block. Independent held-out patterns (silence, singles, all pairs) evaluated with recovered resources and frozen weights. Also count online winner responses >0.5 on training inputs and winner capture by branches already frozen at the end of A (not branches stabilizing during B). All baseline blocks and intervention A blocks matched previous learning implementation to 1e-12. All resources in [0,1], all finite and counts reconciled.

## Results after B, overlapping inputs (percent)

| Mode | A response | B response | Unrelated FP | Balanced score | B joint capture by old frozen branches |
|---|---:|---:|---:|---:|---:|
| No depression | 99.61 | 72.10 | 21.34 | 82.26 | 43.92 |
| Fig1B, 50 ms | 100 | 100 | 73.00 | 63.50 | 0 |
| Fig1B, 200 ms | 100 | 98.28 | 66.24 | 66.45 | 63.59 |
| Fig1B, 1 s | 99.98 | 82.17 | 33.48 | 78.80 | 49.30 |
| Fig1C, 50 ms | 100 | 100 | 68.89 | 65.56 | 11.55 |
| Fig1C, 200 ms | 100 | 89.73 | 46.78 | 74.04 | 54.35 |
| Fig1C, 1 s | 99.88 | 74.89 | 25.70 | 80.84 | 43.74 |
| Start after A, 50 ms | 99.61 | 78.80 | 31.30 | 78.95 | 57.86 |
| Start after A, 200 ms | 99.61 | 78.80 | 31.29 | 78.96 | 44.41 |

A/B are positive response rates, not accuracy. Balanced score averages mean A/B sensitivity and specificity across unrelated classes. All overlapping runs fail the simultaneous A>=90%, B>=90%, FP<=10% criterion and strict distinct-branch specialization. In disjoint case baseline passes 11/20; Fig1C 1 s also 11/20 but balanced score drops 90.73 to 89.66%; no depression variant beats baseline mean balanced score in either family.

At strongest depression Fig1B 50 ms no branch is frozen after A (mean 0 vs 1.4 at baseline), so zero old-branch capture is not success. On B joint inputs its active winner responds >0.5 only 0.91% of the time, despite 100% positive responses on rested probes. Attenuation prevents the original annealing from consolidating; rested weights become broadly responsive. With intervention after A, old stabilized weights retain A but new input still gets captured and the balanced score worsens. This test holds depression parameters identical for all contacts; real target-specific heterogeneity and presynaptic spiking are absent. The test is not a rejection of biological short-term depression in general.

## Decision

Do not adopt this addition to the target architecture. The next step should study independently validated dendritic competition with local potentiation/depression and normalization, not stack compensating arbitrary gates on this toy rule. Literature: Legenstein & Maass (2011), DOI 10.1523/JNEUROSCI.5684-10.2011. Reproduction first, then sequential overlapping-feature adaptation.

