# DS-E024 — preregistration

Role CODEX / MENDEL. Capability under test is learning which observed input pairs predict outcomes, then transferring to held-out combinations. This is an isolated synthetic pilot, with no core, UI or private state changes.

## Evidence and assumptions

Follow [DARWIN](../../research/DARWIN-PREDICTIVE-STRUCTURE.ru.md), informed by [CAJAL](../../research/CAJAL-PREDICTIVE-STRUCTURE.ru.md) and the [E023 POPPER audit](../DS-E023/POPPER.md). E023 supplied composition and anchors. Factored structure learning is established work (Strehl, Diuk and Littman 2007, as reviewed by DARWIN). No novelty or general intelligence claim is made.

Four independent uniform observed state bits and two uniform action bits form a six-bit key. Each of three outputs is a fixed deterministic essential Boolean function of a uniformly sampled pair of distinct inputs. Pairs and functions are sampled independently per output and hidden from learners. Factorized inputs, a two-parent cap and conditionally independent output models are given. The learner knows the candidate pair family and Beta(1,1) row prior. It receives no actual parents, function or world identifier. This is not general structure discovery.

## Frozen design

Executable Git blob SHA256 (LF) **e84e46e73341b6b8ee1c9c54fd206b8edaf1274fc8ef79433152210d1a1a92f0**. Main seeds 240100–240111, development seed 240001 only. Split RNG uses the world seed, world RNG seed + 1000000, stream + 2000000, fixed random pairs + 3000000, shuffled prefix + 4000000 + checkpoint. Bootstrap seed 240099. No dev seed is included in test.

Choose four held-out states of 16 by rejection sampling until all 150 essential pair/function candidates have distinct signatures on the 48 training keys. Enumerate before any outcomes are generated. Stop if no split is found in 10000 attempts. This verifies identifiability from the full training support, not guaranteed coverage by the finite sampled stream. Sample 256 training keys with replacement, uniformly over training states and four actions. All models receive the same stream. Evaluate all 16 held-out keys at 16, 32, 64, 128 and 256 observations. Evaluation is frozen and does not select models or update counts.

Compare online evidence-weighted pair tables against a full-key Beta table, fixed independently random pairs, true-parent Beta tables (privileged oracle), maximum-evidence pair selection, independently rebuilt batch Bayesian mixture with the same prior, prefix-shuffled outcomes and probability 0.5. Equal evidence ties use lexicographic pair order. Prefix shuffle preserves whole output vectors and uses no future observations. The unstructured diagnostic draws independent fixed random outcomes for each full key, with the same split and stream; it has no true pair oracle. It is not a second hypothesis test.

Report mean log loss in bits per output, Brier score, ten-bin calibration error and bins, true-pair posterior mass and selected pairs per output. Goal is output 0 equal to one. Choose among actions maximizing predicted probability, averaging uniformly over ties within 1e-12. Goal regret is the true best achievable outcome minus the tie-averaged outcome, averaged across held states. Report all worlds and frozen checkpoints. Compare against oracle regret to obtain the goal gap.

## Decision and cost

At 64 transitions require a mean reduction of at least 0.1 bits/output against both flat and random-pair controls, with positive lower bounds of paired 95% percentile bootstrap intervals over worlds (2000 resamples). At 256 require mixture loss minus oracle loss at most 0.1 bits/output. Reject support if the shuffled model also gains at least 0.1 against both controls at 64; investigate leakage if comparable gains appear. Compare max-evidence to mixture and prefer the simpler selector if equal or better at comparable cost. Batch and online posterior weights must agree within 1e-9. Record failure without further tuning or experiments.

One CPU process, target and stop budget 60 CPU seconds, absolute ceiling 300 seconds, 512 MiB peak process RSS. Check budgets between worlds and at completion. Record wall, CPU, RSS, serialized JSON state bytes, table-row updates and training CPU by model, including prefix rebuilds. Evaluation and other overhead are included in total CPU. Energy NOT_MEASURED. No paid work, network, or persistent learner state. Independent POPPER review remains pending before substantive scientific acceptance.
