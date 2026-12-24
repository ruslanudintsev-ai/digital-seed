# POPPER independent audit — DS-LIFE-EXPOSURE-FEASIBILITY

**REVISE (reproduction portability only). PASS for the numerical dev stop.** The registered gate fails for all 36 lives. No heldout or integration is justified. The readout comparison is informative within this generator, but does not establish an intrinsic limit on learning or a general advantage of temporal nearest neighbours.

## Scope and provenance

Capability tested — acquire random cause-to-code associations and retain them across one uninterrupted A/B/C/return life. The falsifiable gate requires each initial endpoint to reach 95% and every subsequent sampled drop to be at most 5 percentage points. No semantic transfer is defined.

Read the canonical course, project rules, POPPER role and DS-CONTINUOUS-LIFE audit. Git ancestry is `f06dec5 → acc78f2 → 1982396`. The result commit adds only the report, raw data, metrics and execution records. The execution record names the registration head and its manifest hash matches the local bytes. All seven registered input hashes match the working files. The registered files match the Git blobs after newline normalization. A token search in tracked Python, Markdown and JSON at the parent of registration found no earlier references to the four dev seeds. These records support the stated sequence, with no independent timestamp attestation.

The manifest hashes raw working-tree bytes. Git blobs use LF, while several working files use CRLF and the new runner, analyzer and protocol have mixed endings. Thus a clean checkout on another machine can fail the byte-hash preflight even with identical normalized source. The local reproduction below used the matching working bytes. Preserve this limitation in any future reproducibility instructions. No registered input or evidence was changed.

## Independent recomputation

Read the 36 JSONL records directly. Checked unique seed/method/level keys, checkpoint schedule and pair counts, target lengths, all endpoint scores, maximum drops over every later checkpoint, gate flags, first two consecutive threshold hits and censor stamps including recorded costs. All match metrics.json. Recomputed all 24 paired contrasts against temporal within the same world and level. The report's means and contrasts agree at displayed precision.

Below, counts are worlds out of four. Initial counts refer to A/B/C endpoints. Retention counts require all three maximum drops ≤5 pp. Return requires both A and B ≥95% at the return endpoint. Sustained counts require two adjacent sampled points within the phase, with both groups passing for return.

| Method | Level | Initial A/B/C | Retention | Return | Gate | Sustained A/B/C/return |
|---|---:|---|---:|---:|---:|---|
| temporal | 32 | 0/0/1 | 3 | 3 | 0 | 0/0/0/3 |
| temporal | 64 | 0/4/4 | 3 | 4 | 0 | 0/1/3/4 |
| temporal | 128 | 1/4/4 | 2 | 4 | 0 | 0/4/4/4 |
| second_ridge | 32 | 4/1/0 | 0 | 0 | 0 | 3/1/0/0 |
| second_ridge | 64 | 4/1/0 | 0 | 0 | 0 | 4/1/0/0 |
| second_ridge | 128 | 4/1/0 | 0 | 0 | 0 | 4/1/0/0 |
| temporal_ridge | 32 | 0/0/0 | 0 | 0 | 0 | 0/0/0/0 |
| temporal_ridge | 64 | 0/0/0 | 0 | 0 | 0 | 0/0/0/0 |
| temporal_ridge | 128 | 0/1/0 | 0 | 0 | 0 | 0/0/0/0 |

The registered gate omits a separate return accuracy requirement. Adding it changes no decision. A final-point hit alone is censored for the sustained statistic. A small drop from a poor initial endpoint can satisfy retention without demonstrating useful memory.

| Control minus temporal | Level | A pp | B pp | C pp |
|---|---:|---:|---:|---:|
| second_ridge | 32 | 55.47 | −8.01 | −43.16 |
| second_ridge | 64 | 42.19 | −14.26 | −47.36 |
| second_ridge | 128 | 18.36 | −17.58 | −47.56 |
| temporal_ridge | 32 | 9.77 | −17.19 | −45.21 |
| temporal_ridge | 64 | 8.59 | −26.17 | −52.05 |
| temporal_ridge | 128 | 1.17 | −16.02 | −49.71 |

Both ridge variants trail temporal on C in all 12 paired world/level comparisons. The levels share worlds and prefixes, so these are not 12 independent replicates. Temporal A rises from 43.75% to 81.64% on average between 32 and 128. This is evidence for an exposure effect within this range and protocol, without a gate pass.

## Access, history and basis

Reconstructed the four registered worlds in memory. Their stream hashes match the raw records, and the 32/64/128 prefixes have balanced cause counts in each phase. Each level starts a separate life. Prefixes are nested within phases, while later phases inherit different amounts of prior experience. The level contrast therefore combines current exposure with previous history. All methods receive the same ordered pairs and labels. Probes are fixed within world and excluded from updates. Neither learner receives cause, phase or world IDs. Sensory features and accumulated state can still carry implicit phase information.

The E016-B temporal encoder accumulates half the sum of the two frame outer products as covariance and the symmetric cross-product as its temporal statistic. Every 16 pairs it whitens covariance with eigenvalue clipping and a 0.1 floor, then takes the top six eigenvectors of the whitened temporal statistic. The resulting basis is whitening times those directions. The temporal ridge encoder uses the same rule and receives no labels. Independently checked the basis metric against batch formulas at refreshes 16 and 32 on seed 122700, and the ridge Gram and cross-products against batch calculations at 15/16/17/31/32. All matched within numerical tolerance. Between refreshes the basis is fixed; at refresh the ridge re-encodes all stored labelled second frames.

There are four shared output codes. A has four causes with one per code, B has eight with two per code, and C has sixteen with four per code. Assignments are independently permuted within groups. Equal codes across causes or phases do not establish a shared cause. A mismatched first frame can still have the same code as the second cause. Repeats add noisy observations of fixed assignments. There are no additional independent code assignments. The first frame contributes to the unsupervised basis, while prediction uses the second frame.

Nearest neighbour selects the closest stored second frame under the current projected squared distance and returns its code. Its metric in sensor coordinates is basis × basis transpose. Ridge fits four one-hot targets with unit L2 penalty, no intercept and argmax. Its feature-space penalty and the whitening scales matter. The raw ridge uses 32 sensor dimensions and the temporal ridge six transformed dimensions. The shared-basis comparison removes one representation difference and leaves the readout objective, global versus local decision geometry and accumulated examples different. A global linear readout must fit the shared codes across all seen phases without an explicit phase ID. The results do not prove linear inseparability, nor that arbitrary code collisions alone cause the gap. No phase-conditioned or alternative-penalty control was run.

## Resources and reproduction

| Method | Worker CPU s | Sum of life CPU s | Max life RSS bytes | Final state bytes |
|---|---:|---:|---:|---|
| temporal | 66.25 | 64.640625 | 59,371,520 | 399,662–1,536,463 |
| second_ridge | 1.9375 | 0.328125 | 52,367,360 | 372,781–1,459,670 |
| temporal_ridge | 4.84375 | 3.171875 | 53,157,888 | 383,918–1,470,807 |

Each method used 35,840 pairs across 12 lives, or 71,680 frames. Each life uses 40 × level pairs. Worker CPU includes startup and generation, whereas life CPU starts after model construction and excludes world generation. Life wall sums were 64.9475/0.3580/3.1838 s respectively. RSS is a process lifetime peak including evaluator and generator and may include earlier levels in the same worker. Pickle protocol 5 sizes depend on the different state representations and exclude evaluator data. CPU is not energy. Energy NOT_MEASURED. Recorded limits were respected. The worker total is supported by execution-end.json, not independently recoverable from life timers alone.

In one fresh Python process with one BLAS thread, imported the registered runner, generated existing dev seed 122700 and called its life function for all nine original method/level combinations without writing results. Stream hashes, targets, every prediction, pair counts and state sizes matched. CPU was 18.844 s, below 120 s. Runtime and UUID identity were not required to match. No new seeds, heldout, private state, UI, core changes or paid compute were used.

## Interpretation and next decision

The bounded finding is that the unchanged local readout achieves high C accuracy where both specified linear readouts fail, including on the same temporal basis. This is useful evidence about the chosen readouts under shared history. The gate combines acquisition and retention and is sensitive to weak initial A and to the choice of readout. It cannot diagnose unavoidable sample scarcity, establish semantic transfer or demonstrate an autonomous learner. No equal-quality speedup follows when the ridge methods fail the gate. Stop this exposure ladder at 128.

For a later decision only, the discriminating question is whether the C gap comes from a global linear decision rule over arbitrary shared codes or from information lost in the representation. A separately registered, matched-history comparison of a local readout and a global readout on frozen identical features, with a controlled label assignment that is linearly realizable versus arbitrary, could distinguish these explanations. Declare any privileged diagnostic labels or phase information explicitly. Do not repeat this ladder solely to obtain another confirmation.

## Per-life endpoints

Percentages below are rounded to four decimals. Drop is the maximum subsequent fall from each initial endpoint, in percentage points. Return gives the final A/B scores.

| Method | Level | Seed | A/B/C % | A/B/C drop pp | Return A/B % |
|---|---:|---:|---|---|---|
| temporal | 32 | 122700 | 32.8125/88.2812/94.5312 | 0/1.5625/0 | 96.875/94.5312 |
| temporal | 32 | 122701 | 51.5625/83.5938/96.875 | 0/1.5625/1.9531 | 98.4375/95.3125 |
| temporal | 32 | 122702 | 35.9375/84.375/94.9219 | 0/0/3.9062 | 100/100 |
| temporal | 32 | 122703 | 54.6875/87.5/94.5312 | 7.8125/1.5625/0.3906 | 95.3125/99.2188 |
| temporal | 64 | 122700 | 48.4375/100/99.6094 | 3.125/3.9062/0 | 100/98.4375 |
| temporal | 64 | 122701 | 64.0625/95.3125/98.8281 | 3.125/0/0.7812 | 100/98.4375 |
| temporal | 64 | 122702 | 62.5/100/100 | 14.0625/3.125/0 | 100/100 |
| temporal | 64 | 122703 | 56.25/95.3125/98.0469 | 1.5625/0/0.7812 | 98.4375/99.2188 |
| temporal | 128 | 122700 | 67.1875/100/100 | 1.5625/2.3438/0 | 100/99.2188 |
| temporal | 128 | 122701 | 95.3125/100/100 | 6.25/0/0 | 100/100 |
| temporal | 128 | 122702 | 81.25/100/100 | 6.25/0.7812/0 | 100/100 |
| temporal | 128 | 122703 | 82.8125/99.2188/99.2188 | 0/1.5625/0 | 100/99.2188 |
| second_ridge | 32 | 122700 | 100/100/33.2031 | 56.25/40.625/11.3281 | 57.8125/83.5938 |
| second_ridge | 32 | 122701 | 100/70.3125/71.4844 | 35.9375/26.5625/10.5469 | 70.3125/56.25 |
| second_ridge | 32 | 122702 | 100/67.9688/49.6094 | 50/10.1562/1.5625 | 50/71.875 |
| second_ridge | 32 | 122703 | 96.875/73.4375/53.9062 | 53.125/12.5/10.5469 | 62.5/68.75 |
| second_ridge | 64 | 122700 | 100/100/33.9844 | 53.125/35.9375/15.625 | 60.9375/82.0312 |
| second_ridge | 64 | 122701 | 100/79.6875/71.4844 | 32.8125/32.0312/14.0625 | 73.4375/57.0312 |
| second_ridge | 64 | 122702 | 100/78.9062/54.2969 | 50/11.7188/7.8125 | 50/79.6875 |
| second_ridge | 64 | 122703 | 100/75/47.2656 | 56.25/9.375/8.2031 | 73.4375/67.9688 |
| second_ridge | 128 | 122700 | 100/100/32.0312 | 59.375/35.1562/13.2812 | 60.9375/82.8125 |
| second_ridge | 128 | 122701 | 100/78.125/74.6094 | 39.0625/35.9375/18.3594 | 75/54.6875 |
| second_ridge | 128 | 122702 | 100/75.7812/53.5156 | 50/13.2812/6.25 | 50/72.6562 |
| second_ridge | 128 | 122703 | 100/75/48.8281 | 53.125/9.375/10.9375 | 75/65.625 |
| temporal_ridge | 32 | 122700 | 50/76.5625/31.25 | 12.5/14.0625/10.5469 | 60.9375/77.3438 |
| temporal_ridge | 32 | 122701 | 56.25/71.875/68.75 | 4.6875/35.9375/16.7969 | 75/48.4375 |
| temporal_ridge | 32 | 122702 | 51.5625/60.1562/50.3906 | 18.75/0.7812/2.3438 | 50/73.4375 |
| temporal_ridge | 32 | 122703 | 56.25/66.4062/49.6094 | 20.3125/7.8125/1.9531 | 68.75/67.9688 |
| temporal_ridge | 64 | 122700 | 51.5625/78.9062/28.125 | 14.0625/10.1562/5.4688 | 59.375/84.375 |
| temporal_ridge | 64 | 122701 | 78.125/69.5312/64.0625 | 31.25/44.5312/11.7188 | 75/47.6562 |
| temporal_ridge | 64 | 122702 | 64.0625/68.75/46.875 | 25/2.3438/1.9531 | 50/74.2188 |
| temporal_ridge | 64 | 122703 | 71.875/68.75/49.2188 | 23.4375/7.8125/3.125 | 68.75/66.4062 |
| temporal_ridge | 128 | 122700 | 79.6875/96.0938/28.5156 | 40.625/23.4375/5.8594 | 64.0625/81.25 |
| temporal_ridge | 128 | 122701 | 87.5/85.9375/73.8281 | 23.4375/53.125/20.7031 | 75/50.7812 |
| temporal_ridge | 128 | 122702 | 73.4375/78.9062/48.4375 | 26.5625/10.9375/3.125 | 50/75 |
| temporal_ridge | 128 | 122703 | 90.625/74.2188/49.6094 | 43.75/10.1562/3.5156 | 68.75/68.75 |
