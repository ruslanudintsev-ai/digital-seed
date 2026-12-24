# DS-B001 — aggregation and unit audit

Status: exploratory only, no model calibration.

## Evidence and unresolved issue

On 2026-12-22, 68 of the 457 archived assets were ingested and 1,729 acquisition data arrays inspected. Every inspected array declared volts, conversion 1e-12, offset 0 (939 development, 627 excluded-pilot, 163 holdout metadata only). Four independently selected pilot recordings had raw voltage values near -0.07 and acquisition description "Vm (Volt)". The NWB conversion rule therefore gives implausibly tiny voltages; the inferred raw-volts interpretation is consistent with the paper but is NOT authoritative confirmation. No holdout response values were opened or summarized; only metadata and checksum verification. No model changes or fits.

Sources:
- DANDI frozen release: https://doi.org/10.48324/dandi.001281/0.251110.1752
- NWB specification, physical-unit conversion: https://nwb-schema.readthedocs.io/en/latest/format.html
- Barzó et al. (2025), https://doi.org/10.7554/eLife.100390.3 (Methods/Table 4)

The paper reports 457 passive recordings drawn from 99 patients, while the frozen public archive has 98 distinct subject keys. Do not equate subject keys with the study's complete patient population until resolved. The published study restricts fast electrophysiology to 331 recordings with series resistance <=30 MOhm. Our current extraction does not establish equivalent quality screening; its AP metrics are exploratory. Baseline is prestimulus voltage, not necessarily uncompensated resting potential. Spike detection uses a positive peak gate and derivative-based onset, not the authors' exact script. Latency uses peak time, not necessarily onset. F-I slope here is an OLS fit across accepted positive steps, including subthreshold steps; exact authors' fitting range is not available. Refractory periods require a distinct biological protocol; the 800 ms step series cannot establish them. Do not equate numeric agreement with validation.

## Reproducible summary

```sh
python -m digital_seed.dandi_summary /path/to/digital-seed-b001-data summary.json
```

The script consumes completed atomic feature manifests, checks their frozen catalog identity, reports missing assets, groups metadata with the paper's seven age bins, reports unit signatures, and summarizes **development only**. Metrics are computed per recording before aggregation, and both recording-weighted and equal-donor-weighted descriptive distributions are emitted (n, mean, sample SD, median, 5/25/75/95 percentiles). This avoids treating thousands of APs or multiple cells from the same donor as independent subjects. Missing values remain missing; coverage is reported separately. Deliberately no pass/fail biological score or inference about causality. Do not draw final cohort conclusions from partial ingestion. Holdout features are rejected if present.

## Before calibration

1. Obtain authoritative clarification of the voltage conversion (archive authors or original acquisition metadata); preserve originals.
2. Finish ingest/check integrity, reconcile subject keys and protocol, quantify missingness and age coverage.
3. Determine availability of series resistance and holding-current metadata and align feature extraction with published measurement definitions.
4. Fix target metrics and calibration protocol based on development only. Independently verify frozen model on the untouched holdout; do not tune using holdout results.

Potential inquiry (not sent): "In DANDI 001281 release 0.251110.1752, CurrentClampSeries data are labeled volts, conversion=1e-12, offset=0; raw baseline values are around -0.07, with description Vm (Volt). Could you confirm whether raw stored values are already in volts (conversion should be 1), and whether the stimulus conversion and offset should be applied as declared? Are per-cell series resistance, holding current and exact feature extraction definitions available? We want to avoid silently rescaling data."

## Candidate independent sources (not downloaded or scored)

- Allen Institute [DANDI 000023, frozen release 0.210914.1900](https://doi.org/10.48324/dandi.000023/0.210914.1900): 318 assets, 56 subject identifiers, 12.4 GB, CC-BY-4.0. Human cortical Patch-seq, linked to [Berg et al. 2021](https://doi.org/10.1038/s41586-021-03813-8) and [authors' analysis code](https://github.com/AllenInstitute/patchseq_human_L23). Strong candidate to independently check adult L2/3 glutamatergic cell properties, including diversity by subtype and depth. One-second long current steps and short 3 ms pulses differ from DS-B001's 800 ms steps; match protocols rather than pooling responses. Access metadata and unit QC before any comparison; verify donor/center independence and reserve this reference from tuning.
- [Howard et al. 2022](https://pubmed.ncbi.nlm.nih.gov/36377463/), curated adult human recordings from 118 cells and 35 donors aged 21–59, several cortical layers. Select only compatible L2/3 cells, explicitly exclude mice and unmatched layers, confirm archive release and conversion before use. This is an alternative independent cohort, not confirmation of the unit anomaly in 001281.

Do not infer childhood maturation from these adult cohorts. Do not download another entire archive before evaluating a minimal metadata/pilot sample. The first dataset's conversion remains unconfirmed and no model calibration is authorized yet.

## Mechanistic validation — prepare before fitting (2026-12-22)

A literature-supported route from the membrane mechanisms to measurable predictions, not an implementation or official experiment yet. Current `digital_seed/neuron.py` provides classical HH Na activation/inactivation gates m/h and a delayed-rectifier K activation gate n, with fixed reversal potentials and leak. It has no K inactivation gate, HCN current, ion concentration dynamics, temperature scaling or axial compartments. LIF and Izhikevich are phenomenological controls; they cannot be assessed as explicit channel mechanisms. Modifying peak spike shape alone would not address these omissions.

| Mechanism | Independent observable / perturbation | Comparison plan | Existing limitation |
|---|---|---|---|
| Voltage-gated Na | Voltage clamp: activation/inactivation curves, time constants, recovery across holding potentials | Compare fitted conductance model to data, hold out voltages and pulse intervals, verify current sign and magnitude, check AP rise/repeated firing without refit | Classical squid m/h rates, not human calibrated |
| Voltage-gated K | Voltage clamp: outward current, voltage dependence, activation/inactivation and recovery | Same protocol, compare normalized and absolute conductance with membrane area explicitly accounted for; assess AP repolarization and sustained responses in current clamp | Classical n activation only |
| HCN | Negative-current sag and rebound; paired before/after channel blocker in human L2/3 cells | Compare within-cell changes under matched protocol; candidate must predict the change without refitting unrelated parameters | No HCN mechanism in current HH |
| Recovery / refractory | Paired stimuli with varying intervals plus Na recovery voltage-clamp reference | Distinguish probability of second AP, operational absolute/relative refractory intervals, and channel recovery kinetics; not interchangeable | LIF fixed timer; HH biological validity unknown |
| Maturation | Age-specific channel abundance/kinetics and passive membrane observables | Seek developmental measurements distinct from cross-sectional age associations; no unsupported interpolation as physiology | Adult data cannot identify a causal developmental law |

### Primary evidence candidates

- Wilbers et al., Science Advances 2023, [article](https://doi.org/10.1126/sciadv.ade3300), [VU research dataset record](https://research.vu.nl/en/datasets/data-for-human-voltage-gated-na-and-k-channel-properties-underlie/), [data/model files DOI](https://doi.org/10.34894/L5J0SD). The VU record and final institutional PDF give L5J0SD (zero followed by S), while one indexed rendering gives another identifier; verify the repository's actual file manifest before use. The paper measured human and mouse supragranular pyramidal-cell Na and K voltage dependence and kinetics; these provide a direct constraint beyond firing statistics. Published channel models may be reference controls only, not substitutes for independent validation. Data files have not been fetched or inspected.
- Kalmbach et al., Neuron 2018, [article](https://doi.org/10.1016/j.neuron.2018.10.012), demonstrated that HCN blockade altered sag and other intrinsic properties in human supragranular pyramidal cells; effect varies with depth. [Independent study, Nature Communications 2021](https://doi.org/10.1038/s41467-021-22741-9) reports L2&3 sag amplitude before vs after HCN blocker as 1.3±0.9 vs 0.2±0.3 mV (13 paired cells, specific protocol). These are study summaries, not universal parameter targets or tolerances.

### Prospective gates (no new model or run)

1. Obtain source files and exact protocols, isolate human cell class, verify calibration, definitions, temperature, sample counts and units. Record missing fields and differences between somatic and nucleated/other patch preparations.
2. Reproduce the data extraction on development reference only; characterize within-donor or repeated-measure variation. Reserve held-out conditions before parameter fitting. Do not equate pharmacological specificity with proof of a unique molecular mechanism.
3. For a future approved model change, first validate rate/gate mathematics and convergence under voltage clamp; then compare unmodified predictions in current clamp with DS-B001's independent donors. Compare baseline HH and phenomenological controls; do not claim success by adjusting a parameter to every trace.
4. Preserve failures and report both currents and voltage outputs, uncertainty, physical units and compute cost. More detailed channels require evidence and must improve a prespecified physiological observable, not context classification.

Current gate: DS-B001 remains in data-ingestion/unit-audit phase. No architecture edits, no calibration and no new experimental stage launched.

### Dataverse source audit — version 3.0 retrieved

Public API `https://dataverse.nl/api/datasets/:persistentId/?persistentId=doi:10.34894/L5J0SD` returned OK, dataset version 3.0, 65 unrestricted files totaling 20.27 MiB. Relevant DataFile IDs, declared bytes and SHA-1:

| File | ID | Bytes | SHA-1 | Status |
|---|---:|---:|---|---|
| Figure1/data_fig1.xlsx | 318665 | 2543679 | 1dcc78336acaba23dffe5db8631006bebee71234 | downloaded, hash verified |
| Figure2/Na_data_fig2.xlsx | 318668 | 548562 | cd702d7f1ca65b0b88a2565f289740546902e36b | downloaded, hash verified |
| Figure2/K_data_fig2.xlsx | 318669 | 302011 | 287720f8db3b20b167edd9e639dd67b0a1194def | downloaded, hash verified |
| Figure3/data_fig3.xlsx | 318666 | 179094 | 2cb734a19306dadbb3db051d3a55b18b08c86639 | downloaded, hash verified |
| Figure4/data_fig4.xlsx | 318667 | 108029 | 30ba48520d8d27a7f4db8aaa6abc7ae0f80ba7d3 | downloaded, hash verified |

Published Figure 1 workbook has 340 data rows, including 180 human rows and 36 unique human recording identifiers, five repeated frequencies. Read XLSX as XML (no macros/external code executed). Independent descriptive aggregation of all human rows per frequency (36 paired recordings at each, not 180 independent cells):

| Stimulus frequency Hz | Mean first AP upstroke (mV/ms) | Mean per-recording AP20/AP1 upstroke (%) |
|---:|---:|---:|
| 10 | 388.03 | 94.02 |
| 25 | 382.65 | 90.55 |
| 40 | 376.40 | 88.53 |
| 55 | 372.29 | 86.82 |
| 70 | 367.83 | 84.38 |

This is derived from the authors' processed workbook, not an independent extraction from raw traces and not an estimate of donor count. The fall in upstroke speed across repeated pulses supplies a quantitative candidate benchmark for sustained firing; its protocol differs from DS-B001's 800 ms steps. No fit and no claim of physiological validation. The archive additionally contains model source scripts and binaries; do not run downloaded binaries or scripts without inspection. Initial attempts at several files failed at the data-server redirects/transport; checksums must pass before interpretation.

The verified Na Figure 2 workbook contains 16 human and 33 mouse recording rows. Following the source workbook's column definitions and inspecting (not executing) the hash-verified plotting script, the Hnarrow waveform recordings give the following mean normalized Na current amplitudes (relative to the first imposed action-potential waveform): human AP2 0.7467, AP20 0.7952, AP50 0.7960, AP100 0.7669, AP200 0.7487 (n=16 throughout; AP200 sample SD 0.1211); mouse AP200 0.5167 (n=33, SD 0.0883). The paired-pulse current is a mechanistic assay, not a count of spontaneously generated spikes. These results independently summarize the authors' processed data; no inference of unique channel kinetics, raw-trace replication or biological validation yet. Keep the exact imposed stimulus waveform and protocol as prerequisites for quantitative comparison. The potassium and kinetics workbooks remain pending.

Reproduce the verified Figure 1 and Na Figure 2 summaries (including sample SD and missing-data counts) with `python -m digital_seed.ion_reference /path/to/digital-seed-ion-reference summary.json`. The checked-in [ion-reference-summary.json](ion-reference-summary.json) contains only derived aggregate statistics, not individual records. The reader verifies archive size and SHA-1 before parsing XLSX as XML and rejects duplicate recording/frequency rows.

### Remaining channel workbooks verified

All five selected workbooks now match archive byte sizes and SHA-1. Potassium Figure 2 has 14 human and 11 mouse recording IDs. Under the imposed human AP waveform, AP200/AP1 mean normalized K current is 0.42745 (SD 0.12022, n=14) in human cells and 0.27362 (SD 0.07663, n=11) in mouse cells. This does not mean a corresponding reduction in total firing or in every K-channel subtype.

The voltage-clamp workbooks provide fitted half-activation and half-inactivation voltages (mV). The following are unfiltered descriptive means (sample counts in parentheses), rather than an exact replication of paper QC:

| Channel | Species | Half-activation | Half-inactivation |
|---|---|---:|---:|
| Na | Human | -32.13 (19) | -65.40 (19) |
| Na | Mouse | -37.88 (15) | -74.82 (15) |
| K | Human | -3.03 (13) | -52.69 (11) |
| K | Mouse | -7.91 (29) | -64.81 (28) |

In Figure 3, the authors' plotting script references an exclude field absent in the downloaded workbook, so exact filtering cannot be reproduced from the current archive as-is. Do not silently infer exclusion flags. In Figure 4, missing values are excluded per metric. The JSON produced by ion_reference.py now includes all five verified workbooks and per-metric n and SD; report these as independent aggregation of processed source tables, not raw trace reproduction, causal proof or a calibration result.

## Allen independent pilot: direct archive verification

DANDI 000023 release 0.210914.1900 API returned 318 assets, 56 distinct subject keys and 12,401,578,899 bytes. Select the smallest asset deterministically for an ingestion pilot only (not a future independent performance test): 53c59d3d-c9c2-4150-af4d-b47f05db7696, 11,362,853 bytes. Downloaded SHA-256 matches archive metadata: 1dbb96d916233e9971910ac60f378b6d4cfb8fc902820acecba50d4a490b46a8.

The file contains 16 CurrentClampSeries and 5 VoltageClampSeries at 50 kHz. Unlike 001281, the declared voltage conversion for current-clamp response is approximately 0.001 V per stored unit, and current stimulus conversion approximately 1e-12 A per stored unit, offset zero; applying these attributes produces plausible mV and pA ranges. This demonstrates that conversion is dataset-specific, not that 001281's metadata has been officially clarified. The example current-clamp sweeps contain a ~10 ms, 50 pA diagnostic prepulse early in the record, followed by a 1-second long main step (or 3 ms short main pulse) at 1.02 seconds. Thus the earlier DS-B001 extractor's single contiguous 800 ms step assumptions cannot be reused directly. Segment pulses, identify probe versus main stimulus using documented protocol, and preserve prepulse/holding state in future matched comparison. Electrophysiological subtype assignment for this asset not verified; no model scoring or calibration performed. Use this pilot to develop ingestion only; any subsequent holdout must exclude this donor. No mass download of the second archive.

The strict pilot parser (python -m digital_seed.allen_protocol PILOT.nwb OUTPUT.json) verifies the authoritative SHA-256, aligns stimulus and response sampling, and segments the applied current without reading the response values. It recognizes all 10 long and 4 short regular protocols; the two adaptive finder sweeps remain explicitly unsupported. The [pilot protocol output](allen-pilot-protocol.json) records prepulse, main and recovery boundaries. It is not a validated general Allen extractor and does not score the model. At the latest main-cohort snapshot, 123/457 completed manifests contained 3,121 voltage arrays, all with the same disputed 1e-12 conversion. No calibration.

Integrity is a separate gate: python -m digital_seed.dandi_integrity DATA_DIR compares the local ingest SHA-256 and path/size with authoritative DANDI asset metadata. It does not open holdout response data; per-asset results are stored in local integrity/ manifests and successful unchanged checks are skipped on repeat. A locally generated checksum alone is not proof of archive conformity. Any mismatch or missing authoritative digest remains explicitly unresolved before model calibration.


### Recording quality metadata checkpoint

Read HDF5 metadata only (no holdout voltage/current responses) for 124 completed files, 3,140 acquisition sweeps. All 3,140 stored bias_current, bridge_balance and capacitance_compensation values are NaN (not measured/reported here); no named series/access resistance or temperature fields were discovered by the metadata name scan. The inspected structure has an electrode description and sweep table; this is not a confirmed source of numerical series resistance. Do not interpret NaN as zero, substitute input resistance for electrode series resistance, or assume the published fast-feature filter (Rs <=30 MOhm) has been replicated. The data cannot support that filter with these metadata alone. Explicitly label all AP shape/rise measurements exploratory pending access/series-resistance information or use a separately documented quality-controlled independent corpus. A successful authoritative SHA-256 audit for all 124 files in this checkpoint confirms the metadata limitation is present in the archived files, not a transfer error.

### Published channel model source review (reference only)

Four small original NMODL source files downloaded and SHA-1 verified from Dataverse v3.0, not compiled or executed:
- 318629 Figures5_6/MOD/na_human.mod (B199D70C3D0E7A2E991FD8D26C54B1318E3C0970)
- 318563 Figures5_6/Current_clamp/mod/na_human.mod (EF158980E4BB427C97CFB8F379CD63006130B3B2)
- 318647 Figures5_6/MOD/k_human.mod (D299B3430ECDA7A94F6D1C37AC76B2878052C7D5)
- 318566 Figures5_6/Current_clamp/mod/k_human.mod (622F7C9867E727A3DC7DEA1F9BA2EFBFB94CFD3A).

The source distinguishes single-channel reference versions from mixed-human/mouse current-clamp variants that include a conductance fraction. The latter default fraction is 0.5: do not mistake it for a fully human reference. The published Na model separates the steady-state gate curves from transition time constants and has temperature scaling. The K model uses an activation gate and two inactivation states (fast and slow) plus a non-inactivating fraction. This is mechanistically richer than the current DS classical HH n gate. Its phenomenological mixture is not a molecular identification of channel subtypes. Distinct reference temperatures (Na 25°C, K 34°C) and conductance units must be considered when comparing. Refer to [Wilbers et al. methods](https://doi.org/10.1126/sciadv.ade3300).

**Static numerical concern, not independently reproduced in NEURON:** in each of the four sources the rate function's near-singular guard checks v+th, while the expression has a removable singularity at v-th=0. The mathematical limit of a*x/(1-exp(-x/q)) at x=0 is a*q. The special branch shown in the source does not visibly preserve that prefactor. The guard may therefore miss the singularity or handle the wrong voltage, depending on table interpolation and simulator evaluation. Do not blindly copy it. A later isolated numerical audit should compare analytic limits, continuity on both sides, step convergence and gate bounds before considering these models for a biological comparison; preserve original code and explicitly record any numerical repair. The static reading alone does not invalidate the paper or its measured data. No source code was incorporated into Digital Seed and no changes to our neuron were made.

### Independent analytic probe of published rate expression

Reimplemented the scalar arithmetic only (IEEE-754 double, JavaScript), without running NMODL or changing Digital Seed. For f(V)=a(V−th)/(1−exp(−(V−th)/q)), the removable limit at V=th is a*q. An expm1-based evaluation with the limit at zero provides the comparison. The archived branch condition uses V+th and its fallback lacks the factor a; values below use the published Na and K activation parameters from the verified current-clamp source.

| Case | Voltage mV | Correct continuous rate | Literal archived arithmetic |
|---|---:|---:|---:|
| Na activation at th | -58.5923560662 | 1.9717756052 | NaN (0/0) |
| Na at -th | +58.5923560662 | 25.0758372695 | 67.8069097848 |
| K activation at th | -29.9617980169 | 0.1216539501 | NaN (0/0) |
| K at -th | +29.9617980169 | 1.1062691313 | 36.5522037058 |

At V=th±1e-6 mV both general-expression evaluations closely agree. This is a confirmed issue in the literal scalar expression; actual runtime impact in the published NEURON model, including lookup interpolation and the voltage path in each experiment, remains untested. It cannot be used to discredit the recorded biological data. Preserve the original source; a corrected, stable implementation would be an explicit numerical variant requiring independent checks.

Reproduction snippet (not the upstream program):
```js
const continuous = (v,th,a,q) => {
  const x=v-th;
  return Math.abs(x/q)<1e-8 ? a*q*(1+x/(2*q)) : a*x/(-Math.expm1(-x/q));
};
const literal = (v,th,a,q) => Math.abs((v+th)/q)>1e-6
  ? a*(v-th)/(1-Math.exp(-(v-th)/q)) : q*(1+(v-th)/q/2);
for (const [th,a,q] of [
  [-58.59235606617833,.2139849270413559,9.21455371864071],
  [-29.961798016904638,.018459250585411965,6.590405688881463]
]) for (const v of [th-1e-6,th,th+1e-6,-th])
  console.log(v,continuous(v,th,a,q),literal(v,th,a,q));
```

### Likely scope of the scalar rate issue — lookup-table sensitivity

An independent arithmetic check evaluated a hypothetical 200-point uniform lookup grid from -120 to +100 mV (199 intervals, matching the sodium source's stated TABLE range). For both Na activation rates (opening and closing), no grid point hits the singularity or erroneous fallback interval. The maximum relative numerical difference between literal and stable scalar expressions at these grid points is below 1e-15. Nearest points to the opening singularity and opposite signed fallback point are -58.090452 and +59.095477 mV, respectively, while the actual parameter is ±58.592356 mV. If the simulator uses that grid without direct evaluation, the narrow branch problem may be bypassed. This is not a NEURON runtime replication.

For K activation, the source comments out TABLE, so direct evaluations may be relevant. Exact singularity is at -29.961798 mV for opening, and erroneous fallback interval around +29.961798 mV has half-width 6.59e-6 mV. Given these extremely narrow voltage windows, the error need not occur in a typical time trajectory, even though it exists in the function. Test actual recorded voltage histories and runtime before claiming any study-level impact. No evidence yet that the paper's conclusions are affected. Keep the author inquiry focused on numerical reproducibility, not allegations about biological results.

### Classical HH steady-state comparison (no calibration)

Using the existing Digital Seed hh_rates equations exactly as implemented (squid-origin rates), solve for half of maximal steady-state conductance activation rather than the half point of the elementary gate: m_inf^3=0.5 for Na, n_inf^4=0.5 for K; h_inf=0.5 for Na inactivation. Bisection on [-150,100] mV with 100 iterations and stable expm1 rate arithmetic gives:

| Endpoint | DS classical HH (mV) | Human workbook mean (mV) | DS – human (mV) |
|---|---:|---:|---:|
| Na conductance activation half-point | -26.5571 | -32.1251 | +5.5680 |
| Na inactivation half-point | -62.3075 | -65.3957 | +3.0882 |
| K conductance activation half-point | -18.8820 | -3.0315 | -15.8505 |
| K inactivation half-point | not represented | -52.6861 | not applicable |

Human references are unfiltered processed Wilbers Fig. 3/4 data (Na activation/inactivation n=19/19, K n=13/11); the biological voltage-clamp protocols and temperatures differ from the classical HH theoretical steady state, and peak conductance after finite steps is not necessarily the asymptotic value. Thus these are descriptive discrepancies, not established parameter errors or validation tolerances. The K activation difference and missing K inactivation identify concrete candidate mechanisms to investigate after reference confirmation; not a reason to adjust values now. No model changes, fits, holdout scores or network experiments.

Reproduce the theoretical half-conductance comparison with python -m digital_seed.hh_reference experiments/DS-B001/ion-reference-summary.json OUTPUT.json. See the generated [HH comparison](hh-reference-comparison.json). The test asserts the current baseline reproducibility, not a human-target fit. It never changes the neuron or reference measurement.


### Frozen donor split: complete age metadata before download completion

Age-group coverage was determined for all 98 archived donor identifiers using local NWB metadata of arrived files and one public DANDI asset metadata record for each remaining donor (no holdout response traces opened). The split remains unchanged. All seven published age groups occur in both development and holdout, but the child holdout is particularly sparse: 2 infant, 1 early-childhood and 1 late-childhood donor. In those strata the 28/8/5 recordings do not constitute 28/8/5 independent people. Report limitations at donor level, use donor-level uncertainty, and avoid strong subgroup inference or age-causal claims. No reassignments or retuning based on holdout observations. The complete aggregate [age coverage](age-coverage.json) preserves file and donor counts by partition. Reproduce via python -m digital_seed.dandi_age_coverage DATA_DIR experiments/DS-B001/cohort-split.json OUTPUT.json; DATA_DIR contains the local metadata-only snapshot.

## Prospective validation design — draft, not a preregistered calibration run

The three fidelity levels must be evaluated separately. DS-B001 remains blocked for actual human-data calibration until units, eligibility of records and measurement definitions are clarified. This draft defines the structure of a future comparison; numerical acceptance thresholds will be frozen using development/reference measurement uncertainty only, before accessing holdout responses. No model changes or new network stage are authorized by this document.

| Question | Development evidence | Frozen independent evaluation | Failure mode |
|---|---|---|---|
| Can the candidate explain cellular passive behavior? | Resting potential, R input, tau, and sag from compatible human cells with documented holding current and protocol | New donor and stimulus, no cell-specific refitting | Mean voltage matches but resistance or time course differs |
| Can it explain active membrane output? | AP onset/width/amplitude, F-I curve, adaptation, paired-pulse response where measured | New donor and withheld stimulus amplitudes/intervals, exact protocol preserved | Single spike matches while repeated firing or recovery deviates |
| Do represented Na/K channels behave plausibly? | Voltage-dependence and kinetics from documented human voltage-clamp reference | Held-out voltages/pulse intervals or a separately reserved experiment, comparison of absolute and normalized currents when area is known | Fits spike waveform but wrong Na/K currents, inactivation or recovery |
| Does the model reproduce real heterogeneity? | Distribution of observable parameters and cell response across donors | Distribution across independent donors; no tuning to held-out cell responses | One average model fits pooled data while individual biological variation is missed |

### Scoring and comparisons
- Use matched passive/active controls: existing LIF, Izhikevich, classical HH. A human conductance model is a comparison reference, not ground truth. Candidate parameter choices must be frozen before scoring; document parameters, ranges, training data, solver, seeds and software versions.
- No pooled single headline score. Report signed bias, MAE/median absolute error, per-feature sample count, missingness, quantiles and donor-weighted descriptive uncertainty. Use uncertainty intervals resampling whole donors rather than individual cells or APs; for a stratum with too few donors report individual-donor ranges and label it insufficient for inference. Do not cherry-pick successful cells, stimuli or age bins.
- Compare numerical convergence at at least two integration steps and ensure differences are small relative to the physical measurement resolution. Handle absent model mechanisms as unsupported, never zero error. Separate protocol mismatch, unqualified measurements and genuine model prediction failure.
- For population diversity, use a mechanistically justified distribution learned from development only, not optimized individually to holdout cells. A model family can predict a distribution; judge distributional behavior and clearly distinguish this from identifying a specific unseen neuron's exact phenotype.
- Maintain causality discipline: fitting multiple features is not sufficient to identify channel parameters uniquely. Where data support it, use targeted perturbation observables and assess parameter identifiability/sensitivity. If two candidate mechanisms give indistinguishable outputs, report that ambiguity and propose a discriminating measurement.
- Prior exploratory learning and context accuracy results remain preserved but do not enter the loss or evaluation gate of the physiological work. No increase in network size, evolution or claims about intelligence.

### Approval gate
Before the official calibration run, resolve missing physiological metadata, freeze exact measurement and QC definitions, numerical thresholds, development and evaluation protocol, and record the commit/data hashes. If required evidence is unavailable, report unresolved rather than inventing a tolerance. Collective validation requires separate paired-cell/tissue benchmarks and is outside DS-B001.

### Practical Allen pilot replay (no fitting)
Replayed three fixed sweeps of the known pilot with the unmodified default LIF and HH, preserving the prepulse and main current step. Human detected spikes at -110, 80, 240 pA: 0, 3, 23; LIF model events: 0, 0, 46. HH gives 0, 1, 73 for an illustrative 2000 um2 area and 0, 0, 1 for 10000 um2. Neither area is measured for this cell; the large sensitivity prohibits claiming a calibrated comparison. The passive response and baseline also differ. These are diagnostic results only, not holdout scores and not grounds to select area from the same recording. Source: [Allen pilot replay](allen-pilot-replay.json). Reproduce with python -m digital_seed.allen_pilot_replay PILOT.nwb OUTPUT.json. Existing models unchanged.

Extended the pilot replay to all 10 recognized long steps (5 negative and 5 positive). Negative steps: no spikes in recording or the three model conditions. At 70/80/120/160/240 pA the human detected peaks are 0/3/10/17/23, LIF events 0/0/0/17/46, HH 2000 um2 events 1/1/2/63/73, HH 10000 um2 events 0/0/0/0/1. Mean absolute count errors on the five positive steps are 7.2, 21.4 and 10.4 events respectively. This does not select a best model or effective membrane area; these are unfitted exploratory baselines on one known pilot. The same JSON now contains all ten steps.

### Passive calibration does not solve the firing discrepancy (Allen pilot)
A separate exploratory run fitted input resistance and membrane time constant jointly to baseline-subtracted voltage during milliseconds 1-100 of the five negative steps. Rest and reset were set to the median pre-step baseline; threshold and refractory period remained at the original defaults. The measured baseline varied from -84.0 to -77.4 mV. Estimated R = 152.39 MOhm, tau = 13.12 ms, baseline median = -82.28 mV; early negative-response RMSE = 0.892 mV. These are effective single-cell parameters, not direct channel measurements.

| Current (pA) | Human peaks | Default LIF | Passive-only LIF |
|---:|---:|---:|---:|
| 70 | 0 | 0 | 0 |
| 80 | 3 | 0 | 0 |
| 120 | 10 | 0 | 0 |
| 160 | 17 | 17 | 0 |
| 240 | 23 | 46 | 33 |
| Mean absolute error | — | 7.2 | 8.0 |

Positive responses were not used for this fit. A more plausible passive response alone did not improve predicted spike counts. At 240 pA the human mean interspike interval increased from 30.53 to 48.51 ms (first/last three nonoverlapping intervals), whereas both LIF variants retain constant intervals. The active threshold, recovery and adaptation mechanisms remain uncalibrated; a single LIF threshold/reset is not a model of ion-channel adaptation. One known ingestion pilot, not independent donor validation; the main DANDI cohort and simulator defaults remain unchanged.

Reproduce: python -m digital_seed.allen_passive_fit PILOT.nwb OUTPUT.json. [Results](allen-passive-fit.json).

### Active adaptation: waveform signatures in the Allen pilot

Measured all 53 detected action potentials in the five positive long steps (70/80/120/160/240 pA: 0/3/10/17/23). The counts are somatic peak detections, not direct ionic current measurements. For the three trains with at least seven spikes, compare the first and last three nonoverlapping intervals and first/last three action potentials. Define the operational voltage threshold as the first dV/dt >= 20 mV/ms within 5 ms preceding the peak; use a third-order Savitzky-Golay derivative (11 samples at 50 kHz). This is a measurement convention, not a channel activation threshold.

| Step pA | ISI early -> late (ms) | Threshold change (mV) | Upstroke early -> late (mV/ms) | Peak change (mV) | Postpeak minimum change (mV) |
|---:|---:|---:|---:|---:|---:|
| 120 | 83.25 -> 103.67 | +1.99 | 235.33 -> 203.54 | -1.49 | -0.25 |
| 160 | 44.81 -> 68.59 | +2.32 | 235.34 -> 194.15 | -1.86 | +1.05 |
| 240 | 30.53 -> 48.51 | +3.23 | 237.36 -> 184.45 | -2.63 | +1.43 |

At 240 pA, upstroke speed fell 22.3%. The threshold shifts and slower upstrokes retained their signs for nine derivative definitions (10/20/30 mV/ms, smoothing 0.14/0.22/0.30 ms). The minimum within 10 ms after the spike did not consistently become more negative. This is compatible with reduced sodium availability during repeated firing, but cannot identify the responsible channel or exclude potassium-mediated adaptation, calcium-dependent currents, changes in pre-spike voltage or recording artifacts. It is not evidence that one mechanism is sufficient. Do not infer ion current from dV/dt alone.

Mechanistic rationale: [Wilbers et al., Science Advances 2023](https://doi.org/10.1126/sciadv.ade3300) measured differences in human and mouse Na/K kinetics and their contributions to repeated action potential dynamics. [Long-term inactivation of sodium channels as a mechanism of adaptation in CA1 pyramidal neurons](https://pmc.ncbi.nlm.nih.gov/articles/PMC9087813/) provides experimental evidence for a possible mechanism in a different preparation, not a human cortical parameter reference. Calcium-activated and voltage-dependent potassium currents are competing hypotheses; separate voltage-clamp availability/recovery and current-clamp adaptation measurements are needed to distinguish them.

Reproduce: python -m digital_seed.allen_adaptation PILOT.nwb OUTPUT.json. [Per-spike observations and sensitivity](allen-adaptation.json). One known pilot, no new biological validation or core model changes.

### Sodium recovery under fixed membrane voltage

Used the verified Wilbers Fig. 3 workbook (Dataverse v3), whose sodium kinetic measurements were taken at 25 C (paper Methods). Recovery time constants were grouped by actual ia_volt, retaining RsComp > 50 and recovery fit goodness > 0.90. The supplied workbook lacks the plotting script's additional exclude field, so results are descriptive partial-QC summaries, not exact reproduction of the published statistics. Seven voltages are present; the primary comparison uses the four within the source plotting script's <= -75 mV range (19 human and 15 mouse records each).

| Recovery voltage (mV) | Human mean tau (ms) | Mouse mean tau (ms) | DS classical HH tau (ms) | Published human fit tau (ms) |
|---:|---:|---:|---:|---:|
| -90 | 5.97 | 8.88 | 4.03 | 6.00 |
| -85 | 8.44 | 13.18 | 5.08 | 8.35 |
| -80 | 11.85 | 18.36 | 6.28 | 12.15 |
| -75 | 17.65 | 23.42 | 7.50 | 17.56 |

The default HH equations recover faster at all four voltages (mean absolute tau discrepancy 5.26 ms). The intended continuous human rate equations from 318629-na_human.mod match the same-data means closely (0.13 ms); no new fitting was done. This evaluates an analytic reference using the removable singularity's correct limit, NOT the actual third-party NMODL executable or its interpolation. The original squid-based DS HH has no explicit temperature handling: values are the raw implemented default and are not temperature-matched human comparisons. Do not claim human HH kinetics are validated by this exercise.

At -75 mV, an illustrative first-order recovery from full inactivation reaches 43.3% of the recoverable distance to equilibrium after 10 ms using the measured mean tau; the default HH predicts 73.7%. These are derived normalized fractions, not directly measured channel availability or paired-pulse current amplitudes. The independently measured data motivate investigating human-specific rates separately from slow cumulative inactivation and whole-cell firing adaptation. Extended -70/-65/-60 mV rows have reduced n and are outside the original plotting range; do not use them as verified replication or tuning targets.

Source: https://doi.org/10.1126/sciadv.ade3300, https://doi.org/10.34894/L5J0SD. Reproduce: python -m digital_seed.na_recovery_reference DATA_DIR OUTPUT.json. [Results](na-recovery-reference.json). No core model change.

### Isolated sodium gate replay during observed repeated firing

Used the exact 240 pA Allen pilot membrane voltage trace (23 observed spikes) as an imposed voltage command, including the pre-step history. Compared the default HH rates, the intended published human activation rates alone, human inactivation rates alone, and both together. No fitting. For each time step, exactly evolve m and h for piecewise constant voltage; use a shared illustrative sodium reversal of +53 mV and dimensionless conductance-scaled inward current proxy m^3*h*(53-V). Human rates use the source temperature scaling at 34 C; the original HH rates remain unscaled, so hybrid controls are mathematical diagnostic comparisons, not physiologically matched channel models.

| Model | Mean of final 3 peak currents relative to first | Max change on halving dt |
|---|---:|---:|
| Classical HH | 29.72% | 0.032 pp |
| Human activation only | 35.78% | 0.270 pp |
| Human inactivation only | 79.77% | 0.241 pp |
| Both human gate rates | 54.36% | 0.398 pp |

Peak proxy is measured within +/-2 ms of each observed voltage peak; first peak normalized to 1, no reset between APs. The full human kinetic reference preserves substantially more predicted current than the classical HH rates in this waveform, although replacing only inactivation gives the highest ratio. This does not establish the best model: the current was never measured in the Allen file under this imposed waveform, and voltage was imposed rather than predicted. The observed reduction in real AP rise speed cannot be equated with the computed decrease in sodium current. The authors' separate AP-clamp waveform needs to be downloaded and matched against measured currents before claiming reproduction, especially because the available experimental curve uses Hnarrow while their model script uses H_wide. No claimed improvement in biological fidelity or change to the simulator.

Reproduce: python -m digital_seed.allen_na_clamp PILOT.nwb OUTPUT.json. [Full results](allen-na-clamp.json). Source of human rates https://doi.org/10.34894/L5J0SD, source study https://doi.org/10.1126/sciadv.ade3300.

### Archived Hwide AP-clamp replay: exploratory matched-waveform result

Verified H_wide.csv (15,095,411 bytes, SHA-1 e209550ce746483de580459f7d8e40de91ec3667) against the archive. It contains 240 voltage peaks; used the first 200, starting at 199 ms as in the authors' first-five script, 125 kHz sampling, -10 mV liquid-junction adjustment, and 34 C human kinetics. The published script compares measurements in amps_na.csv, whose means exactly match Hnarrow columns, despite simulating H_wide.csv. To avoid that mismatch, used the workbook Hwide columns for the actual human comparator (16 recordings; mean AP200/AP1 73.27%). No source binaries or scripts executed. This is our independent ideal voltage command implementation, not an exact NEURON simulation. The paper reports sodium reversal +53 mV (current-clamp solution), while the APclamp helper sets +141 mV. We report both as explicit sensitivity conditions, not a claim that either reproduces the actual NEURON runtime.

| Gate configuration | AP200/AP1 at +53 mV | MAE, 200 APs | AP200/AP1 at +141 mV | MAE, 200 APs |
|---|---:|---:|---:|---:|
| HH default | 82.57% | 6.65 pp | 87.20% | 11.11 pp |
| Human activation | 97.01% | 18.96 pp | 91.61% | 14.69 pp |
| Human inactivation | 109.99% | 26.75 pp | 94.96% | 15.79 pp |
| Both human gates | 93.60% | 15.09 pp | 89.37% | 11.66 pp |

At the same +53 mV reversal, default HH has lower error for this specific waveform despite its worse human recovery time constant in the previous comparison. At +141 mV the default and human reference errors are close, and both human gates retain more current than measured. Refinement dt=.008 to .004 ms on first five APs changes ratios by at most 0.21 percentage points. The mismatch is not explained by that numerical resolution alone. Do not infer a superior biological model from this result: the classical rates are not temperature matched; the source measurement and simulation may differ in exact protocol; the native clamp and table interpolation have not been reproduced. Preserve the negative result, no parameter changes. This closes the exploratory sodium replay for today; potassium kinetics and native reference reproduction remain future work.

Reproduce: python -m digital_seed.wilbers_na_clamp DATA_DIR OUTPUT.json. [Full results](wilbers-na-clamp.json).

### Potassium recovery: processed human measurements, no calibration

Source: Wilbers et al. (2023), https://doi.org/10.1126/sciadv.ade3300, Fig. 4F; archive https://doi.org/10.34894/L5J0SD v3, verified data_fig4.xlsx. Temperature 34 C. Fig 4F depicts 200 conditioning pulses to +40 mV, recovery at -80 mV and a test pulse. The exact conditioning pulse widths/intervals have not yet been recovered, so the complete current protocol is not simulated or claimed reproduced. The printed figure covers 4–8464 ms, whereas the processed workbook's 10 common delays for the selected recordings are 50–7538.67 ms. Keep those distinct.

Selected rows with finite rec_tau1: 12 human, 14 mouse (matches panel F counts but author exclusion flags unavailable). Missing slow fits: 1 human, 4 mouse. Values below are descriptive arithmetic means across recordings, not donor-independent significance tests.

| Measurement | Human | Mouse |
|---|---:|---:|
| Current ratio at 50 ms | 35.01% (12) | 26.67% (14) |
| Current ratio at 7538.67 ms | 80.03% (12) | 64.11% (14) |
| Fast recovery tau | 254.54 ms (12) | 315.31 ms (14) |
| Slow recovery tau | 2483.91 ms (11) | 3079.75 ms (10) |

The intended published human K gate equations (318647-k_human.mod, analytic singularity limit) yield at -80 mV a fast gate tau of 232.54 ms, slow recovery tau of 2789.79 ms; the classic DS HH has no K inactivation gate and therefore no comparable recovery mechanism. Current-ratio recovery is not the same observable as normalized gate availability; no claim of quantitative prediction or exact replication from comparing those time constants. Activation fits from workbook with positive tau and goodness of fit >0.9 are preserved in JSON; not equated to elementary gate tau (m^2 vs n^4 and finite stimulus). No change to neuron core. No DANDI response calibration/holdout access.

Reproduce: python -m digital_seed.k_recovery_reference DATA_DIR experiments/DS-B001/k-recovery-reference.json. Tests: python -m unittest discover -s tests -p test_k_recovery_reference.py. Next: recover exact conditioning timing from source protocol and measure comparable current-ratio trajectory before considering changes to the neuron.

### Archived K recovery simulation protocol versus experimental protocol

Seven previously missing source files were retrieved from Dataverse v3 and individually SHA-1 verified: 326242 channel_tools.py, 326241 channel_kinetics.py, 326237 fit_k_hh_cma_human.py, 318536 plots_fig4.py, 318535 stats_fig4.py, 318542 apclamp_k.py, 318543 amps_k.csv. Read only, no downloaded code executed.

The actual modeling routine K_recovery_ss uses a constant 5 s step to +40 mV after 2 ms at -120 mV, then -80 mV for (2+10*i)^2 ms, i=0..9, then +40 mV for 5 ms, with dt=.5 ms. This differs from the 200-pulse experimental conditioning train in Fig. 4F; exact biological pulse width and spacing remain unknown. The source fit uses the same experimental data. For a distinct sanity check we independently applied the archived ideal voltage sequence to the intended human K model and default HH, and separately substituted the actual measured recovery delays. No VClamp dynamics are emulated. State updates use analytic constant-voltage exponential steps and report peak proxy over each 5 ms test pulse (excluding endpoints), normalizing by the longest delay for exploratory shape comparison only. The absolute experimental normalization is to the first conditioning pulse and cannot be directly compared. At the measured delays:

| Model | First/longest delayed peak ratio | Mean absolute normalized shape difference |
|---|---:|---:|
| Human recording means | 43.75% | -- |
| Classic HH | 100.00% | 22.06 pp |
| Published human K gate model | 28.30% | 5.78 pp |

Refining dt=.25 to .125 ms changes normalized ratios by at most 0.0092 pp. The inactivation mechanism reproduces the broad slow recovery shape better, but underestimates early recovery and is not independently validated. Neither model was fitted here. The default HH K gate rapidly deactivates at -80 mV and lacks an inactivation state, so long recovery is absent. Refuse to treat the difference as a precise biological accuracy score.

Recovery row selection in the preceding analysis was finite rec_tau1. The author plotting script instead selects the named K_IKrecv2_1_h0_DA_0 protocol; all 12 human rows and 14 fitted mouse rows match that name, plus one mouse recording with missing fast tau but a measured current ratio. Therefore previous mouse curve is a complete-fast-fit subset, not exact plot reproduction. The human curve is unchanged. Source activation plot also uses voltage >= -10 mV and fit goodness >.8 rather than our exploratory >.9 filter; our summaries remain explicitly separate.

Reproduce: python -m digital_seed.k_recovery_replay experiments/DS-B001/k-recovery-reference.json experiments/DS-B001/k-recovery-replay.json. 4 focused tests PASS. No simulator core change or DANDI holdout access.

### First five APs: archived potassium current replay

Source apclamp_k.py (Dataverse v3 318542, SHA-1 verified) uses H_wide.csv, 125 kHz, crop 199–307 ms, 34 C, EK=-101 mV; the LJP=16 variable is declared but not applied in that script. Our independently implemented ideal voltage replay preserves that raw command and initializes at its first sample, without VClamp dynamics or authors' executable. Peak windows are -1/+2 ms around each voltage AP, normalized to the first peak; the original script uses a global current-peak detector and max normalization. Verified amps_k.csv (318543) human means for these first 5 APs exactly match the 14 human recordings' amp_h_n columns of K_data_fig2.xlsx, although the workbook labels do not establish the exact underlying waveform variant. All comparisons therefore exploratory, not an exact biological replication.

| AP | Human recorded mean | Default HH | Human gate model |
|---|---:|---:|---:|
| 1 | 100.0% | 100.0% | 100.0% |
| 2 | 86.7% | 143.5% | 105.8% |
| 3 | 79.6% | 138.1% | 100.8% |
| 4 | 73.7% | 131.9% | 97.0% |
| 5 | 72.1% | 128.0% | 93.9% |
| MAE | -- | 45.86 pp | 17.08 pp |

Halving dt .008 to .004 ms changes normalized peaks by at most .035 pp. The published inactivation mechanism improves this exploratory comparison, but neither model reproduces the observed decline adequately. Possible protocol, initialization and peak extraction differences remain; no parameter tuning. No change to DS core. Source: https://doi.org/10.1126/sciadv.ade3300 and https://doi.org/10.34894/L5J0SD. Reproduce: python -m digital_seed.wilbers_k_clamp DATA_DIR experiments/DS-B001/wilbers-k-clamp.json. Numerical test: test_wilbers_k_clamp.py.

### Sensitivity of first-five K replay to protocol conventions

24 combinations: two models, full archived prehistory vs author's 199-ms crop, voltage offset 0 vs hypothetical -10 mV, peak windows [-1,+2], [-1,+4], [-2,+7] ms. No fitting. Original script does not apply the offset; the -10 mV alternative is a sensitivity control, not a correction selected from data.

Human gate model error ranges 17.05–19.00 pp; classical HH 45.82–51.13 pp. Predicted fifth/first current ratios range 93.87–97.11% and 127.92–133.20%, respectively; measured ratio 72.14%. Broader peak windows did not change these results. Keeping the prehistory changes the ratio by less than 0.03 pp. Thus these three tested conventions do not explain the discrepancy and the human model's relative improvement is robust to these limited choices. Remaining causes may include unseen waveform variants, clamp dynamics, incomplete channel model, or other assay differences; not identified. No change to channel parameters. Keep the negative result.

Reproduce: python -m digital_seed.wilbers_k_sensitivity DATA_DIR experiments/DS-B001/wilbers-k-sensitivity.json.

### Native NEURON confirmation from original source

Installed NEURON 8.2.7 (34cf696c4+, 2025-05-21) and NumPy 1.26.4 in a separate WSL Python 3.12 virtual environment, using official PyPI Linux wheels; no system packages changed. NEURON wheel SHA256 df6374137d6218e817645d37c06c8d0cd4a3afc910de70ffd63b7a4a2f57d633. Compiled verified unmodified 318647-k_human.mod and 318629-na_human.mod (SHA-1 d299b3430ecda7a94f6d1c37ac76b2878052c7d5 and b199d70c3d0e7a2e991fd8d26c54b1318e3c0970). No archived DLL or third-party Python script executed. Compiler notes GLOBAL tadj is not thread-safe; this run single-threaded. Paper used NEURON 7.8, so this is a modern runtime confirmation, not a version-exact replication.

Used the exact archived Hwide first-five crop, 34 C, single compartment with diam=10 um, Ra=200, cm=1, VClamp and Vector.play; K raw voltage EK=-101mV, Na -10mV shift ENa=141mV. Measured maxima in [-1,+2]ms windows around detected membrane APs. All currents finite. Refined dt .008 to .004ms. Native potassium AP5/AP1 = 93.9052%, independent ideal voltage calculation = 93.9046%; max difference over 5 APs is 0.0011 pp. For Na, native AP5/AP1=79.4011% vs independent 79.4314% (the independent Na uses a wider peak window). Voltage clamp deviates from command by at most 0.36mV. Exact original signal waveform variant still uncertain and the published model does not match the measured K AP5/AP1=72.1422%. Consequently numerical replay of the archived model is independently supported, but biological agreement is not established. No tuning or core changes.

See native-ap-replay.py and native-ap-replay.json. Reproduce in a fresh environment with python 3.12, pip install neuron==8.2.7 numpy==1.26.4; place only the two verified MOD files (renamed k_human.mod and na_human.mod) into a clean directory and run nrnivmodl there. From that directory run python PATH_TO/native-ap-replay.py DATA_DIR. See https://pypi.org/project/neuron/8.2.7/ for the official wheel.

### Interpretation against the published Fig. 5C

The apparent K mismatch is not a newly established error in the publication: the authors explicitly acknowledge poorer agreement of their K model with the measurements (Results, Fig. 5C, https://doi.org/10.1126/sciadv.ade3300). Their plotted lines normalize simulated peaks by the maximum among the five APs, but the experimental amp_h_n values normalize by AP1. The simulation peak is the second AP, not the first. Our native run gives the following two normalizations:

| AP | Measured / AP1 | Native / AP1 | Native / max |
|---|---:|---:|---:|
| 1 | 100.0% | 100.0% | 94.5% |
| 2 | 86.7% | 105.8% | 100.0% |
| 3 | 79.6% | 100.8% | 95.3% |
| 4 | 73.7% | 97.0% | 91.7% |
| 5 | 72.1% | 93.9% | 88.8% |

The maximum-normalized values visually agree with the published red curve in panel C (qualitative reading of the PDF figure, not numerical digitization). Matching the first-pulse normalization for both model and data is necessary for a current-retention comparison. The discrepancy remains. The paper's main claim concerns species differences and does not claim perfect K-current reproduction. This is a known limitation, now independently quantified, not evidence of misconduct. Next discriminate competing mechanisms with separate voltage-clamp observables and independent recordings; do not optimize to this five-AP curve.

### Independent axonal Kv1 reference, not interchangeable with soma

Mittermaier et al. (2024), Nature Communications 15:10340, https://doi.org/10.1038/s41467-024-53901-2, Fig. 2. Human L2/3 axonal whole-bleb recordings: DTX-I reduced peak outward current by 55±6% (SEM), indicating a substantial Kv1-sensitive component; inactivation following 3-s +20mV steps had fast and slow fitted time constants 120 ms and 1.3 s, recovery 111 ms and 1.0 s. Reported activation/inactivation half-voltages -7/-43 mV, slopes 24/13 mV; voltages not corrected for liquid junction potential. This is an independent population and compartment, not a replacement of the somatic Wilbers model.

An explicitly derived Boltzmann availability curve is 92.14% at -75mV, 71.57% at -55mV and 53.84% at -45mV. Recovery following full inactivation over 200 ms would restore 83.5% of the recoverable distance for the fast component, 18.1% for the slow component. No weighted average is reported because component weights are not specified here. These curves are algebraic consequences of published fits, not independent measurements or simulation verification. No claims about actual memory formation.

Attempted Figshare API (403), EuropePMC full-text/supplement paths and publisher source file access (unsuccessful); no raw electrophysiology accessed. Authors explicitly state raw recordings are not public. Do not fabricate raw values. Keep source tables as pending retrieval, DOI https://doi.org/10.6084/m9.figshare.24793218.v1. Reproduce derived reference: python -m digital_seed.axonal_kv_reference experiments/DS-B001/axonal-kv-reference.json. Next compare a separately designated axonal model to this reference when axon stage is authorized; do not tune soma to it.

### Native confirmation of archived trap0 arithmetic defect

Using the same original compiled MOD files and NEURON 8.2.7, directly invoked h.trap0_k_human and h.trap0_na_human at the published activation-rate centers, adjacent voltages and opposite-signed centers. This is actual compiled NMODL execution, not the earlier JavaScript arithmetic probe.

| Model | V (mV) | Native result | Correct continuous value |
|---|---:|---:|---:|
| K | -29.9617980169 | NaN | 0.1216539501 |
| K | +29.9617980169 | 36.5522037058 | 1.1062691313 |
| Na | -58.5923560662 | NaN | 1.9717756052 |
| Na | +58.5923560662 | 67.8069097848 | 25.0758372695 |

Native and continuous rates agree closely on both sides of the singularity. Confirms an actual numerical edge-case defect in the source function (wrong guard and prefactor), not merely a transcription concern. Does NOT demonstrate a significant impact on published voltage-clamp simulations: Na uses lookup interpolation; the K and Na five-AP native replay produced finite output and agreed closely with independent stable arithmetic. No source repair has been applied. Reproduce from compiled source as described in native replay: python native-rate-probe.py; see native-rate-probe.json. Author communication would require a concise reproducible report and user approval before sending.

### A/B of numerical correction, no parameter fitting

Compiled a separate copy of exactly the same two verified NMODL files. Only trap0 was changed: use abs((v-th)/q) for its small-argument guard; use the analytic Taylor limit a*q*(1+x/(2*q)+(x/q)^2/12) for x=v-th. All channel parameters remain identical. Original sources and compiled artifacts are preserved.

After correction every one of the eight targeted direct probes is finite and agrees with the stable reference within 2.23e-16 absolute error. However, the native first-five voltage-clamp A/B gives exactly identical normalized peaks in all four combinations (K/Na; dt .008/.004 ms). Thus the defect is real but did not affect this particular simulation. Correcting it does not repair the biological mismatch. Do not extrapolate this result to every possible voltage history or NEURON runtime. No integration into Digital Seed core.

Reproduce: use prepare-corrected.py ORIGINAL_MOD_DIR NEW_MOD_DIR (verifies input SHA-1), compile in the separate directory with nrnivmodl, then invoke native-rate-probe.py and native-ap-replay.py as above. Results corrected-rate.json and corrected-ap.json. Technical supplement with native defect evidence was sent to the corresponding author on 23 Dec; no response yet.

### First active single-compartment replay using published human channel densities

Retrieved and SHA-1 verified archived currentclamp.py, cc_tools.py and gbar_na.csv/gbar_k.csv. Used their 10x10 um single-compartment geometry, 34 C, Ra=200, cm=1, Rm=10000 ohm cm2, EK=-86, ENa=+68, leak reversal=-70 mV; human channel vshift=-10 mV. Densities were read from the all-human endpoint (row 1.0, column 1.0) of the published grid, Na=114.47655 and K=29.04574 pS/um2. No new fit. This is source-inspired independent setup with standalone human MOD channels; the authors' mixed mechanism copies and original density-fitting code were not executed.

At a 3-ms current pulse the bounded 1-pA-grid search gave 20 pA threshold (dt=.1 ms, detection -20 mV), then five 3-ms pulses at 30 pA and 40 Hz. The cell generates five APs without imposing voltage. At dt=.0025 ms: AP1 peak +50.68mV, AP5 +49.53mV, upstroke 469.32→441.81 mV/ms (94.13%), absolute downstroke 87.16→82.04 mV/ms (94.13%). Halving dt from .005 to .0025 ms changes timings <=.005 ms; all trajectories finite. The original and corrected rate-function variants gave exactly identical results at both steps. This establishes executable active behavior, not biological validation: small patch-equivalent geometry and fitted density grid differ from intact human cell. Do not compare the 20 pA threshold directly to whole-cell recordings. All earlier gaps in K voltage clamp remain.

Reproduce: from either compiled MOD directory run python PATH_TO/native-cell.py. Results native-cell-original.json / native-cell-corrected.json. No changes to Digital Seed core or DANDI data. No paid resources.

### Active-cell comparison with biological 40-Hz recordings

Verified Fig. 1 workbook, 36 unique human recording IDs at 40 Hz, 3-ms pulses and 1.5x threshold in the paper. Compared the published processed maximal derivative values and normalized fifth AP, not a global fit. The modeled geometry is a 10-um compartment, not the biological intact soma/dendrite; the biological traces are filtered at 20 kHz and our finite differences are unfiltered. Same source study, not a separate independent validation cohort.

| Measure | Human mean (SD) | Model dt=.0025 ms |
|---|---:|---:|
| First maximum upstroke (mV/ms) | 376.40 (53.40) | 469.32 |
| First maximum downstroke (mV/ms) | -81.31 (15.55) | -87.16 |
| Fifth/first upstroke | 92.20% (2.96 pp) | 94.14% |
| Fifth/first downstroke | 76.28% (8.13 pp) | 94.13% |

The model preserves repolarization speed much more than the human measurements do (+17.85 pp). Relative upstroke is closer (+1.94 pp), but first absolute upstroke is too high. The same qualitative problem as the isolated K comparison persists in active firing. This is evidence of a discrepancy, not causally identified: other currents, morphology, filter and calibration differences are plausible. No parameter tuning and no DANDI holdout access. Reproduce: python -m digital_seed.active_cell_reference DATA_DIR experiments/DS-B001/native-cell-original.json experiments/DS-B001/active-cell-reference.json.

### Fixed-model frequency transfer, five pulses per condition

Used the same native single compartment, 30 pA, 3-ms pulses, dt=.005ms, no parameter change, frequencies 10,25,40,55,70 Hz (the published Fig. 1 groups). Five spikes and finite trajectories in all cases. Each experimental frequency has 36 human recordings; repeated measurements across frequency are not independent donors. Compare fifth/first derivative magnitude, not absolute AP amplitude.

| Hz | Human rise | Model rise | Human fall | Model fall |
|---:|---:|---:|---:|---:|
| 10 | 96.04% | 100.30% | 98.90% | 98.12% |
| 25 | 93.54% | 99.52% | 89.45% | 96.61% |
| 40 | 92.20% | 94.21% | 76.28% | 94.12% |
| 55 | 91.20% | 84.03% | 68.20% | 89.26% |
| 70 | 89.36% | 71.60% | 63.65% | 82.34% |

At high frequencies the model overly reduces rise speed, yet insufficiently reduces fall speed. The near match at 40 Hz on rise therefore does not establish broad fidelity. Different geometry and filtering remain confounds. Do not tune to this dataset. Numerical refinement at 40 Hz was done separately; other frequencies not yet refined. Reproduce native-cell-frequency.py from the compiled original MOD directory; python -m digital_seed.active_frequency_reference DATA_DIR experiments/DS-B001/native-cell-frequency.json experiments/DS-B001/active-frequency-reference.json.

### Twenty-pulse trains and time-step refinement

Extended the fixed active model to 20 pulses at each of 10/25/40/55/70 Hz, dt=.005 and .0025 ms, retaining identical densities, geometry and 30 pA pulse amplitude. All 200 expected APs across 10 trajectories were generated, finite. The largest change in the twentieth/first derivative ratios when halving dt was 0.122 pp, smaller than the biological discrepancies.

| Hz | Human rise AP20/AP1 | Model | Human fall AP20/AP1 | Model |
|---:|---:|---:|---:|---:|
| 10 | 94.02% | 100.25% | 98.82% | 96.87% |
| 25 | 90.55% | 99.27% | 84.31% | 92.45% |
| 40 | 88.53% | 92.37% | 74.02% | 87.06% |
| 55 | 86.82% | 79.20% | 69.37% | 79.98% |
| 70 | 84.38% | 63.86% | 66.74% | 71.89% |

36 human records per condition, same-study processed observations, not independent donor cohort. Numerical refinement does not resolve discrepancy. Model response at 70 Hz overly loses upstroke speed, while downstroke is closer after longer history. No fit or model modification. Reproduce native-cell-long.py from compiled MOD directory; python -m digital_seed.active_long_reference DATA_DIR experiments/DS-B001/native-cell-long.json experiments/DS-B001/active-long-reference.json.

### Direct observation of gate availability before AP peaks

No intervention: recorded h (Na fast availability), K h1 and h2, and instantaneous current density at 1 ms before each of five AP peaks. At 40 Hz Na h decreased 0.7627→0.7015, K h1 0.8894→0.7664, K h2 0.8897→0.8667. At 70 Hz Na h decreased 0.7627→0.4868, K h1 0.8894→0.7567, K h2 0.8897→0.8649. The much greater relative loss of Na availability accompanies the slowing of upstroke at 70 Hz. This is an internal model measurement, not a biological measurement and not causal attribution. The next discriminating test is a controlled gate-state intervention with original and fixed conductance/voltage protocol, not parameter tuning. Reproduce native-cell-gates.py from compiled MOD directory; raw native-cell-gates.json.

### Counterfactual gate intervention (mechanistic diagnosis only)

At identical geometry, conductances, 30 pA stimuli, 40/70 Hz and 20 pulses, restore selected inactivation gate(s) to their first pre-stimulus values immediately before stimuli 2–20, at the nearest integration grid point. Do not reset voltage, activation gates, or any other state. Compare unmodified control, sham self-assignment, Na h, K h1, K h2, both K gates, and all three. This is an artificial diagnostic perturbation, not a biological claim, model improvement, or fitted model. All 28 trajectories generated 20 finite spikes (560 APs); recorded all 560 gate events; control and sham spike metrics exactly matched each other and the previous unmodified runs at both time steps.

| 70 Hz, dt=.0025ms | Rise AP5/AP1 | Fall AP5/AP1 | Rise AP20/AP1 | Fall AP20/AP1 |
|---|---:|---:|---:|---:|
| Control/sham | 71.45% | 82.36% | 63.86% | 71.89% |
| Restore Na h | 100.10% | 99.24% | 100.28% | 91.53% |
| Restore K h1 | 72.92% | 85.92% | 72.16% | 84.45% |
| Restore K h2 | 71.64% | 82.82% | 66.14% | 74.56% |
| Restore both K | 73.09% | 86.35% | 73.10% | 86.35% |
| Restore all | 100.03% | 102.68% | 100.03% | 102.68% |
| Published human mean | 89.36% | 63.65% | 84.38% | 66.74% |

Na h availability is a major contributor to excessive upstroke slowing in this compartment; replacing its history also increases the downstroke ratio, worsening the existing repolarization mismatch. Restoring K availability increases the fall ratio, consistent with its contribution to in-model repolarization adaptation; fast K h1 has a larger effect than slow h2 in these conditions. These are coupled effects, not independent additive contributions nor proof about human physiology. At 40 Hz the control AP20 rise/fall ratios are 92.37/87.06%; Na h restoration gives 100.12/90.75%, K h1 gives 94.37/96.18%, K h2 gives 92.93/89.23%. No parameter changes, no holdout data access. Next: isolate realistic paired-pulse recovery curves using verified physiological voltage-clamp protocols before considering additional channel mechanisms. Reproduce native-cell-intervention.py from the compiled original MOD directory; raw native-cell-intervention.json.

### Native sodium recovery at matched voltage and two temperatures

Published Fig. 3F in Wilbers et al. (2023), DOI 10.1126/sciadv.ade3300 (https://pure.knaw.nl/ws/files/1125507062/Wilbers2023.pdf), shows 0 mV conditioning/test and 1–168 ms recovery, with the Na kinetics measured at 25 C. Exact pulse widths are not specified in the accessible figure/methods: used a declared 50-ms conditioning step (initialized at 0 mV) and 5-ms test, a near-ideal SEClamp (0.0001 Mohm), 1/2/5/10/20/40/80/168-ms recovery at -90/-85/-80/-75 mV. Original native MOD, no shift, ENa=141mV (same as archived AP-clamp code; ratio normalized within voltage/temperature). This is a figure-inspired assay, not exact reproduction. 25 C matches biological measurement; 34 C is model extrapolation via Q10=2.3, not biological validation. All 128 runs finite; max peak-ratio change halving dt .01 to .005 ms: .01062 pp.

| Recovery voltage | Human measured mean tau, ms (19 recordings) | Native 25 C tau, ms | Native 34 C tau, ms | 10 ms peak / 168 ms peak (25 C / 34 C) |
|---:|---:|---:|---:|---:|
| -90 mV | 5.965 | 6.007 | 2.838 | 81.17 / 97.06% |
| -85 mV | 8.445 | 8.357 | 3.949 | 69.93 / 92.09% |
| -80 mV | 11.854 | 12.160 | 5.746 | 56.31 / 82.55% |
| -75 mV | 17.649 | 17.553 | 8.295 | 43.79 / 70.24% |

The native fitted tau follows the same-study processed means (not independent). At the warmer temperature the same 10-ms recovery has very different current availability. Voltage dependence is strong even without changing any parameters. The effective gate voltage in the prior active-cell experiment includes a -10 mV shift, and its membrane voltage varies over the interspike interval: a fixed clamp cannot directly predict the active-cell response. No calibration or DANDI holdout access. Reproduce native-na-recovery.py from compiled MOD directory; native-na-recovery.json records individual gate states, current peaks, tau, measured clamp voltage and both time steps.

### Native potassium recovery replay

Reimplemented the short archived K_recovery_ss voltage-command procedure (source 326242-channel_tools.py, SHA1 615595a270c6170987757cd35743f5d5b2af0e) in NEURON 8.2.7 with verified original K MOD. 34 C, EK=-101 mV, 2 ms at -120 mV, 5 s conditioning at +40 mV, recovery at -80 mV, 5 ms test at +40 mV. Ten archived recovery delays and ten measured recovery delays, dt=.5/.25/.125 ms, all 60 trajectories finite. For non-grid-aligned biological delays, round command durations as the archived routine does, use exact requested interval for strict test mask; refinement gives maximum .02068 pp change in normalized test-current ratio. Native vs independent ideal-voltage replay differs at most .00348 pp at matched measured delays and .125 ms.

| Recovery time | Human measured peak / initial | Native test peak / conditioning peak |
|---:|---:|---:|
| 50 ms | 35.01% | 25.22% |
| 150 ms | 42.78% | 38.18% |
| 300 ms | 50.21% | 50.32% |
| 1368.75 ms | 67.68% | 71.15% |
| 7538.67 ms | 80.03% | 89.11% |

These denominators are not equivalent: the biological experiment used repeated AP conditioning, the archived fit used one long square pulse. Even when both curves are normalized to their final delay, mean absolute shape difference is 5.784 pp. Thus this confirms native implementation / independently integrated equations agree, not that biological recovery is reproduced. No parameter changes. The next useful comparison is native replay of the measured 200-AP voltage waveform, separating conditioning history from channel kinetics, before modifying the model. Reproduce native-k-recovery.py K-REFERENCE.json from compiled source MOD directory; full results native-k-recovery.json.

### Full 200-AP native K-current replay

Verified archived H_wide.csv contains 240 identifiable peaks at approximately 40 Hz (first 202.216 ms); replayed first 200 to compare published K_data_fig2.xlsx experimental human AP current ratios (14 recordings). Original K MOD, EK=-101mV, 34 C, no voltage offset, 0 or 199 ms initial time, dt=.008/.004 ms. All four traces finite; 800 current peaks. With full preceding history, peak-ratio numerical refinement differs at most .01992 pp, and changing cropped/full history at most .026 pp. No normalization to second-AP maximum.

| AP | Human mean | Model full history, dt=.004ms |
|---:|---:|---:|
| 1 | 100% | 100% |
| 2 | 86.74% | 105.80% |
| 5 | 72.14% | 93.89% |
| 20 | 57.90% | 79.47% |
| 50 | 50.92% | 73.65% |
| 100 | 45.71% | 70.18% |
| 200 | 42.75% | 67.48% |

Across all 200 pulses, descriptive absolute error 24.18 pp. K adaptation deficit persists across five seconds, not only the first five APs. This comparison extends the archive's five-AP simulation, not the exact independent recovery experiment (its 200-AP conditioning voltage command and actual test pulses still need identification; the AP-clamp dataset is a distinct experiment). The discrepancy is compatible with omitted channel dynamics or assay normalization, not evidence of an upstream paper error. No fit or holdout access. Native script and JSON record individual peak currents and timestamps. Reproduce native-k-train.py DATA_DIR in compiled original MOD directory.

### Full 200-AP native Na-current replay and waveform provenance

Same H_wide.csv command with -10 mV liquid-junction correction as archived apclamp_na.py, original Na MOD, 34 C, ENa=141 mV. Full/cropped history and dt=.008/.004 ms; four finite trajectories, 800 peak measurements, max time-step change .0796 pp. The Na_data_fig2.xlsx workbook distinguishes Hwide, Hnarrow, Mwide, Mnarrow waveforms. For an explicitly H_wide command, use the Hwide experimental columns (16 human recordings at each AP). The archived amps_na.csv used by the five-AP plotting script instead matches Hnarrow means exactly at checked APs 2/5/20/200, and plots_fig2.py uses Hnarrow for main Fig. 2. This is an observed command-label/comparison distinction, not a proven reporting error: clarify provenance before drawing conclusions.

| AP | Human Hwide | Native full history dt=.004ms |
|---:|---:|---:|
| 1 | 100% | 100% |
| 2 | 69.45% | 68.67% |
| 5 | 77.04% | 79.41% |
| 20 | 80.49% | 84.19% |
| 50 | 77.16% | 85.74% |
| 100 | 76.04% | 87.19% |
| 200 | 73.27% | 89.33% |

Mean absolute error across all 200 APs relative to Hwide is 11.65 pp; relative to Hnarrow (not matched by filename) 9.43 pp. Long-train mismatch is appreciable even when the first five are close. Native Na recovers faster/more fully under this waveform than human measurements show. This is separate from the high-frequency current-clamp discrepancy: active cell not imposed waveform, and the rates depend on actual membrane trajectory. Do not tune based on these exploratory comparisons. Reproduce native-na-train.py DATA_DIR from compiled original MOD directory; raw native-na-train.json. Sources: Wilbers et al. 2023 DOI 10.1126/sciadv.ade3300; Dataverse 10.34894/L5J0SD, verified H_wide and workbook.

### Conditioning history sensitivity and matched waveform audit

Fig. 4F of Wilbers et al. (2023) shows 200 square depolarizations to +40 mV from -80 mV, followed by delayed test pulses. It does not specify the actual conditioning width/period in the available methods or workbook, so distinguish this from the 200-AP waveform assay. Independently evaluated a declared grid of nine widths (2/5/10 ms) and periods (20/25/50 ms), original K model and measured delays, two test-peak sample intervals .125/.0625 ms. No choice of best parameters. At 50 ms, predicted current recovery relative to first pulse ranges 35.22–80.11% versus measured 35.01%; at 7538.67 ms all variants recover 97.93–99.52%, compared to measured 80.03%. Numerical sampling refinement <=.015 pp. Conditioning details strongly affect early recovery, yet the long-delay discrepancy persists throughout this grid. This is not proof of missing slow states: a much longer recovery, differences in initial state and voltage reference, rundown, and measurement details remain possible. Do not fit these arbitrary protocol choices.

For Na Hwide vs Hnarrow paired observations (16 recordings), the wide-minus-narrow mean at AP2 is -5.22 pp (SD 9.60); AP5 -.41 pp (SD 8.36); AP200 -1.60 pp (SD 6.87). Waveform matters, but this paired empirical difference is smaller than the long-train native Na mismatch. No Hnarrow voltage trace in the v3 local archive manifest, so cannot replay the measured narrow waveform exactly. No new author contact or calibration. Reproduce python -m digital_seed.k_recovery_train_sensitivity experiments/DS-B001/k-recovery-reference.json experiments/DS-B001/k-recovery-train-sensitivity.json.

### Limits of interpretation: persistent recovery deficit and independent mechanisms

Verified Fig.4 workbook per-record audit for the named recovery protocol, restricting to finite existing fast fit. Human n=12: fitted asymptote 81.92% (SD 15.52 pp); last observed value 80.03% (SD 14.37 pp). Eight fitted asymptotes below 90%, nine final measurements below 90%. Mouse n=14: fitted asymptote 76.29%, final 64.11%; not all recoveries approach 100% in the recorded interval. This is not merely an average driven by one cell. The fitted plateau does not prove irreversibly unavailable channels or identify kinetic mechanisms; incomplete recovery, experimental rundown, assay and voltage differences remain alternatives. No model fitting.

Independent primary sources screened:
- Human axonal Kv1, 2024, https://doi.org/10.1038/s41467-024-53901-2: fast and slow recovery 111 ms and 1 s in that axonal assay (prior axonal reference). Not evidence of a somatic 7.5 s deficit.
- Human recombinant Kv4.2 expressed in HEK293 cells: https://pubmed.ncbi.nlm.nih.gov/11507158/ (2001). Evidence for inactivation through closed states and multiple kinetic components; does not establish the composition of native cortical current.
- Human recombinant Na channel isoforms, https://doi.org/10.1111/bph.12534 (2014): distinct activation/inactivation and recovery properties of NaV1.1/1.2/1.3/1.6 in HEK cells. Human cortical axonal immunostaining https://pmc.ncbi.nlm.nih.gov/articles/PMC4172021/ supports NaV1.2 and NaV1.6 expression but does not identify the weights of native somatic channels.
- Rat neocortical axonal slow K current https://pmc.ncbi.nlm.nih.gov/articles/PMC2040919/ reports recovery components around 0.36 and 6.7 s. Rat hippocampal sodium long-lasting inactivation https://pmc.ncbi.nlm.nih.gov/articles/PMC6573147/ is additional mechanistic evidence, not a human calibration source.
- Kv2.1 structural/functional study https://doi.org/10.1038/s41586-023-06582-8 identifies a conformational coupling mechanism controlling inactivation, with frog oocyte electrophysiology at 22 C and rat channel structural construct. Do not import time constants into human L2/3 cells without matched evidence.

Conclusion: separate open/closed/inactivated states and isoform composition are biologically plausible future hypotheses, but no independent same-preparation quantitative evidence found in this search that identifies the extra slow component needed here. Do not add invented slow gates to fit percentages. First resolve original protocol, compare recovery at different voltages / longer intervals when data are available, and seek independent human subtype-specific recordings. Reproduce python -m digital_seed.k_plateau_audit DATA_DIR experiments/DS-B001/k-plateau-audit.json.

### Conditional mathematical recovery bound, not proof of new channel states

For the original independent ideal-voltage K equations, all gates lie in [0,1]. At a fixed recovery voltage, each state evolves monotonically toward its equilibrium; rate-factor=1 means the fast rate does not depend on slow state. For h2 the recovery/inactivation rates differ on opposite sides of the same equilibrium, preserving ordering. Thus initializing all three gates to zero bounds the minimum recovered test current; all gates at one bound the maximum reference current. A tighter bound assumes the reference pulse starts with activation equilibrated at the recovery voltage, but permits fully available h1/h2. At fixed +40 mV test, positive weighted gate products preserve the ordering. 120 combinations of recovery voltage, delay and test width, no parameter fit; sampled peak bounds use identical sample grids.

At 7538.67 ms and 5-ms test:
| Recovery voltage | Lower ratio, arbitrary initial/reference gates | Lower ratio, reference activation equilibrated | Equilibrium ratio, reference activation equilibrated |
|---:|---:|---:|---:|
| -90 | 77.38% | 93.13% | 95.45% |
| -85 | 75.82% | 91.23% | 93.50% |
| -80 | 73.66% | 88.62% | 90.81% |
| -75 | 70.75% | 85.11% | 87.19% |
| -70 | 66.97% | 80.53% | 82.48% |

Observed human mean 80.03% is below the conditional -80 mV bound, not the unconditional bound. Consequently the data do not establish that this model class cannot explain the measurement; the initial reference pulse activation and precise voltage convention are decisive. A 10-mV shift changes the conditional lower bound by more than 8 pp. This strengthens the need for matched protocol and voltage reference rather than gratuitous additional states. Two focused tests, including 300 random initial/reference combinations, pass. Reproduce python -m digital_seed.k_recovery_bounds experiments/DS-B001/k-recovery-bounds.json.

### Reference normalization versus voltage-shift sensitivity

For 200 square pulses (+40 mV, period 25 ms), tested 45 explicit combinations of pulse width 2/5/10 ms, reference holding -120/-100/-90/-80/-70 mV, interpulse/recovery -90/-80/-70 mV, unchanged channel parameters. This diagnostic changes the voltage protocol, not the channel model. After 7.54 s at -80 mV, with reference at -80 mV and width 5 ms, ratio 98.57%; changing only reference holding to -120 mV reduces it to 90.00%. Changing both holding/recovery to -70 mV gives 98.60%, while -120 mV reference and -70 mV recovery gives 81.81%. At 30 s these approach 100%, 91.31%, 100%, 82.96% respectively. Thus a voltage offset shared by both reference and recovery cannot on its own explain the nearly 80% value; a mismatch between reference and recovery voltage/initial state can. This is a counterfactual illustration, not evidence the experiment actually used those conditions. The paper reports -80 mV recovery and uncorrected potential conventions. No reinterpretation as a factual +10 mV error. Exact initial state and protocol are needed. Reproduce python -m digital_seed.k_recovery_normalization experiments/DS-B001/k-recovery-normalization.json.

### Measurement pipeline sensitivity: 125 kHz sampling and 20 kHz filter

Wilbers et al. digitized at 125 kHz and filtered current-clamp voltage traces with 20 kHz Butterworth offline. Replayed unchanged active-cell trains at dt=.0025 ms, 5 frequencies, 20 APs each. Compared raw fine-grid derivative, linear resampling to 125 kHz, and zero-phase squared-magnitude digital Butterworth responses at orders 2/4/8 with reflected 1-ms padding. This is an explicit sensitivity test, not exact MATLAB filter reproduction (order/phase unspecified); no changes to model parameters. All five trajectories finite; all modes detected 20 APs. At 40 Hz the first rise speed changes 469.3 to 468.1–468.9 mV/ms, AP20/AP1 rise 92.37 to 92.38–92.42%, fall 87.06 to 87.07%. At 70 Hz rise falls to 63.84–63.91% versus 63.86% raw. Sampling/filter influence is small relative to current human-model discrepancy in these settings. This rules out the tested filter choices as the main explanation, but not all measurement effects. Reproduce native-cell-filter.py from compiled original MOD directory.

### Current-clamp source variant equivalence

Audited verified 318557-cc_tools.py (SHA1 f64162577fa5dd86892b46570d597e58e083a02b): 34 C, L=diam=10um, Ra=200, cm=1, Rm=10000, EK=-86, ENa=68, leak=-70, channel vshift=-10 for junction potential difference; 3-ms pulses at 1.5x short-pulse rheobase; dt=.005ms and initialization -70mV. These agree with the source-inspired active-cell protocol at 40 Hz. Our bounded threshold search is different from archive stepping search; same threshold for both selected model versions. Archived current-clamp MOD variants have global conductances and human mixture ratios, same rate equations; K algebra groups factors differently. SHA1 318563-na_human.mod ef158980e4bb427c97cfb8f379cd63006130b3b2; 318566-k_human.mod 622f7c9867e727a3dc7dea1f9ba2efbfb94cfd3a. Compiled these exact files in isolated current-clamp-human directory, set both ratios=1 and fixed published density grid endpoint, did not insert zero-weight mouse copies. This is human-only endpoint, not full mixed model or density fitting.

200/200 finite APs across 5 frequencies and two steps. Both variants threshold 20 pA, spike times equal exactly; max absolute differences peak voltage 1.13e-12 mV, rise derivative 2.60e-10 mV/ms, fall 1.21e-11 mV/ms. Thus using the standalone MOD instead of the source's current-clamp MOD does not explain observed mismatch at human endpoint. No changes to physiological calibration. Code audit also flags that original explore2d_accommodation computes rheobase before updating interpolated gbar in each combination; not relevant to our fixed endpoint, not yet proven to affect published plots. Do not claim upstream error from inspection alone.

Reproduce native-cell-cc-human.py in a NEURON 8.2.7 directory with the two verified current-clamp MOD files compiled via nrnivmodl; raw native-cell-cc-human.json.

### Native four-channel current-clamp density update ordering

Source archive 318557-cc_tools.py explore2d_accommodation calculates threshold before calling set_interp_gbars. Thus stimulus amplitude uses the previous grid point density rather than new density (while new human fractions are already set). Other routine sim_plot_overlay_dvdt assigns densities before threshold. Retrieved verified original mouse current-clamp MODs 318560-k_mouse.mod SHA1 8b1761352a44cc57c29f3345242a4060186d84eb and 318561-na_mouse.mod SHA1 84cc161f3c38fc71d399cc998d91f0c60cbd2df1, compiled four original MODs in isolated NEURON8.2.7 directory. Grid values from verified 318551-gbar_na.csv, 318552-gbar_k.csv (exact nodes, no interpolation or fitting). Seven declared representative nodes in forward/reverse order from same initial density, compare stale threshold vs fresh threshold; 1-pA bounded search rather than exact original stepped search, 40Hz, dt=.005ms, 5 pulses, unchanged physiology.

10 of 14 traversal positions have different threshold. For example pure mouse first forward: 14 vs 11 pA. At pure human forward 21 vs 20 pA, reverse 19 vs 20 pA. With fresh threshold, matched positions have exactly identical spike results in both traversal directions; stale threshold results depend on previous position. All 28 trajectories finite with five APs. Maximum effect on fifth/first rise ratio 1.329 pp; fall ratio 1.612 pp. This establishes an order-dependence risk in the archived grid procedure with an independent reproduction, not a confirmed effect on the original complete 20x20 interpolation/plots (different traversal, threshold algorithm and NEURON version). It also cannot explain the larger fixed-endpoint mismatch. No change to source or Digital Seed physiological parameters. Reproduce native-cell-density-order.py DATA_DIR in the compiled four-source current-clamp MOD directory.

### Full 20x20 native grid traversal check

Extended the preceding order-dependence experiment to every exact published grid node (400), lexicographic order matching archive loops and its reverse. 800 node visits, 1600 trajectories of 5 APs, all finite, no missed AP. Independent bounded 1pA search and declared initial density; no interpolation or fitting. 104/400 thresholds differ from fresh in each direction. At 122/400 nodes stale threshold differs between forward and reverse. Correct update order gives exactly equal all spike metrics at all 400 matched nodes. Maximum stale/fresh threshold discrepancy 3 pA; max AP5/AP1 rise delta 1.486 pp, fall .647 pp. This shows order dependence across full grid in present independent implementation. Exact original threshold-search and original mixed starting density/NEURON 7.8 are not reproduced, so do not assert these counts are original plot errors or that scientific conclusions are invalid. Reproduce native-cell-density-grid.py DATA_DIR from verified four-MOD compiled directory; raw JSON contains 1600 trajectory summaries.

### Active-cell geometry and passive membrane sensitivity

Returned to the biological program, not upstream defect hunting. Fixed original Na/K density and passive parameters at the all-human endpoint; varied equivalent equal-length/diameter compartment surface area (314.16, 2000, 5000, 10000 um2). Initial 500ms relaxation then 300ms negative current; compare passive only and active channels, 24 trajectories, dt=.025ms, all finite. No fitting, no DANDI access. Constant-density current (-10pA per 314.16um2) yields the same voltage change for all sizes: passive -31.831mV, active -31.562mV; active rest -70.24mV, passive -70mV. This is a scaling property of the single-compartment equations, not proof of equivalence to complex morphology.

| Area um2 | Active input resistance from -20pA | Time to 63% |
|---:|---:|---:|
| 314.16 | 3170.82 MOhm | 10.025ms |
| 2000 | 490.95 MOhm | 9.80ms |
| 5000 | 196.99 MOhm | 9.80ms |
| 10000 | 98.96 MOhm | 9.85ms |

The small patch geometry explains high input resistance: a unit-area conductance does not make the whole-cell resistance comparable. For the smallest area the fixed -20/-70pA commands lead to very negative, nonphysiological voltages; retain as numerical stress tests, not physiological comparison. The known Allen pilot (estimated ~152 MOhm, ~13.1ms) is not an independent validation population; no geometry/tau tuning based on it. The model will need biologically grounded effective geometry, passive properties and potentially morphology when authorized, separately assess before interpreting whole-cell firing. Reproduce native-cell-geometry.py from compiled original MOD directory.

### Geometry scaling of repeated firing (single-compartment limit)

Same active channel densities and membrane parameters, four equivalent areas 314.16/2000/5000/10000 um2, 40 and 70 Hz, 20 pulses, dt=.005ms. Compared 30pA fixed to 30pA times the area ratio (30, 190.99, 477.46, 954.93pA), no adaptation/fitting. All sixteen trajectories finite. Density-scaled input generated all 160 APs with exact equal peak times across areas; max voltage deviation 1.08e-12mV, rise derivative 2.38e-10mV/ms, fall 1.28e-11mV/ms. Fixed 30pA generated 20 APs at both frequencies for smallest area but zero for each larger area. This follows the single-compartment current balance (all membrane currents and capacitance scale with area): scaling area and injection together cannot rectify normalized AP-shape discrepancy. Geometry can explain absolute threshold/current differences but not the waveform under equivalent current density. Realistic spatial morphology or additional verified mechanisms are separate questions; no new stage or morphology implemented. Reproduce native-cell-area-train.py from compiled original MOD directory.

### Paired-pulse excitability and recovery

Existing single-compartment human Na/K cell at 34 C, no changes to channel or geometry parameters. First 1ms current pulse after 100ms relaxation, second 1ms pulse at 14 onset-to-onset intervals (1–100ms), 10 amplitudes (0.5–8 times the isolated 1ms pulse threshold), dt=.01/.005ms. Rest-only 1pA threshold search yielded 49pA at both steps (not long-pulse rheobase); conditioning 74pA gave one peak, at 1.94ms for dt=.005. Event criterion: local maximum >0mV with voltage below -20mV between consecutive maxima. Strong injected currents can directly drive voltage; these event counts do not alone prove a regenerative AP or an absolute refractory period.

280 finite paired trajectories, 132 with two events, zero with >2. All 140 matched conditions agree in event count, maximum peak-time difference .07ms and peak voltage difference .346mV. At dt=.005:

| Interstimulus onset gap | Smallest tested second current with two peaks | Ratio to isolated threshold |
|---:|---:|---:|
| 1–3ms | None up to 392pA | >8 (tested range only) |
| 4ms | 98pA | 2 |
| 5ms | 74pA | 1.51 |
| 7ms | 61pA | 1.24 |
| 10–100ms | 49pA | 1 |

At 5ms the equal 74pA second pulse yields a peak of only 17.07mV versus 50.77mV for initial AP; at 10ms 37.31mV and 100ms 50.81mV. The recovery of the ability to elicit a peak is therefore not identical to recovery of its shape. Interstimulus gap is not the actual AP-to-AP interval. A measured finite-current window is not a universal absolute refractory duration. No matched human paired current-clamp data identified during this pass, so **this is a model characterization, not biological validation**. Wilbers et al. 2023 (https://doi.org/10.1126/sciadv.ade3300) provide human ion-channel recovery and repetitive firing, not a directly interchangeable paired whole-cell threshold protocol. No fitting or new DANDI data access. Reproduce native-cell-paired.py in the existing compiled original MOD directory; native-cell-paired.json retains all results.

### Independent human L2/3 feature distributions and sustained-current challenge

Planert et al., Nature Neuroscience 29, 455–466 (2026), published 10 Dec 2025, https://doi.org/10.1038/s41593-025-02134-7. Processed data/code https://doi.org/10.6084/m9.figshare.28184126, file 58515709 humandata.zip 1,956,326 bytes; MD5 verified 845ef00b5eb3aa15b2d74a619b7e334e, SHA256 6b0d7244dec5c665a88d0d1828ae842d084bb737a6df9f86561d53d8564c4bfd. Read public table and authors' histogram/extraction scripts without executing their code. Reproduced 901 core pyramidal cells from 22 patients (1560 total recordings; core saved==0, nonmissing etype!=IntN), 15 complete features each. Counts: DoubSpk 27, FastAP 136, LowRin 293, SlowAP 445. All results aggregated, no individual records exported. This independently published cohort is distinct as a data source from the Wilbers channel reference; donor overlap with other cohorts has not been established. Acute human temporal cortex, 34 C, epilepsy surgery context, corrected AP waveforms. Original raw recordings are not publicly distributed, so not a direct paired-pulse reference.

Native unchanged Na/K single compartment: prior equivalent areas 2000/5000/10000 um2; 1s square pulses -100,-50,0,50..1000pA (50pA increments), 150ms relaxation; dt=.025/.0125ms, 138 finite trajectories. 700pA source count corresponds to 1s stimulation per extraction code. Model first-AP metrics use finite differences and a 20 mV/ms onset criterion; model ISI based on peak times, source uses slope times; model t63 not identical to source exponential fit, model input resistance from -50pA rather than mean across four signed pulses. No tuning or DANDI access. At .0125ms for 10000 um2:

| Property | Human median (5th–95th percentile) | Model |
|---|---:|---:|
| Rest mV | -73.33 (-82.79 to -61.98) | -70.24 |
| Input R MOhm | 71.92 (30.77–184.45) | 98.39 (-50pA) |
| Membrane tau ms | 19.30 (12.50–29.41) | t63 9.76 |
| AP threshold mV | -37.19 (-45.77 to -28.05) | -41.45 |
| AP amplitude mV | 84.38 (67.67–97.15) | 83.59 |
| AP halfwidth ms | .870 (.619–1.279) | 1.000 |
| AP upstroke mV/ms | 354.82 (221.50–524.22) | 332.22 |
| AP downstroke abs mV/ms | 82.70 (56.79–120.48) | 74.12 |
| ISI2/ISI1 adaptation | 2.09 (1.21–8.02) | .928 |
| Firing at 700pA Hz | 22 (4–42) | 2 |
| First active step pA | 250 (100–500) | 100 |

This area had 25 spikes at 100pA but only 2 at 700pA (both peak times within the first 12ms), late voltage -4.85mV, consistent with a sustained depolarization and failure to continue firing (mechanism not yet established). At 2000 and 5000 um2, 700pA gave 1 and 2 peaks. All six runs agree that response at 700pA is low; some near-threshold counts differ by 1 between steps (10000 um2 100pA 26/25, 150pA 11/12, 200pA 7/8). A plausible isolated AP shape is not enough: sustained excitability and adaptation fail this descriptive comparison. Do not select geometry from these outcomes or call the reference a holdout after examination. Next test: determine whether persistent depolarization reflects Na inactivation vs K activation using local channel-state measurements and causal counterfactuals, before considering additional biologically supported currents or parameter calibration. No claim of direct equivalence because protocols, geometry and source feature extraction differ.

Reproduction: python planert-reference.py PATH_TO_ZIP (Python stdlib), native-cell-planert.py from compiled original MOD directory (NEURON8.2.7). Raw model summaries and cohort descriptive aggregates saved as corresponding JSON files. Literature search found no matched whole-cell paired-pulse refractory reference; peripheral axon or TMS results cannot establish L2/3 soma refractory period.

### Mechanism of sustained depolarization and failed recovery

Unchanged source-inspired Na/K cell, area 10000um2, 34C, dt .025/.0125ms. 40 trajectories: sustained 100/200/350/700pA, sham, one-time restoration of selected inactivation gates at 500ms, or temporary current interruption 5–100ms (0/-100pA), then resume. No fitting or new channels. At 700pA native baseline generated two peaks in the first 12ms. Na availability h fell from .80694 at baseline to .01280 at 499ms, with membrane voltage -6.58mV, K h1=.06442 and h2=.34402. At 999ms Na h=.01084, V=-4.73mV. A one-time forced return of Na h to its prestimulus value generated one additional peak; K h1 or h2 alone none, both K h gates one, all three inactivation gates two. Sham matched control. Neither interruption up to 100ms nor -100pA during it restored firing. At 700pA all matched comparisons agreed in peak counts; 100/200pA control counts differed by one. A forced gate state is a causal probe inside the model, not a biological treatment or an operational solution; the additional positive peak may include direct artificial state effects.

Followed with 22 trajectories (two dt) of 500ms conditioning at 0,100,700pA, then 2s at zero current, optionally beginning with 20/100ms negative diagnostic pulse (-100,-300,-500,-1000pA), then 100pA for 100ms as a test. No conditioning or 100pA conditioning returned to ~-70.24mV and two test peaks. All 18 strong-conditioning trajectories remained near -6.97mV, Na h near .01 and zero test peaks, despite full current removal and even the tested negative pulses. This is persistent depolarized state in this *particular model*, not evidence that a human neuron behaves so. Results point to self-maintained balance of inward/outward currents, and Na/K inactivation interacts with excitability; a single restoration is not sufficient for sustained recovery. Next distinguish possible stable depolarized equilibrium from slow relaxation by independent steady-state I-V and longer zero-input trajectory, then assess physiology-motivated alternatives. No parameter selection or repair yet. Reproduce native-cell-sustained-mechanism.py and native-cell-block-recovery.py in compiled original MOD directory; corresponding JSON includes channel trajectories and control comparisons.

### Zero-input equilibria: two persistent states in this model

Calculated net steady membrane current on -100..60mV grid (.1mV) using native gate equilibrium initialization and separately the published algebraic activation/inactivation sigmoids (no native lookup-table interpolation for analytic variant). Bisected sign-changing roots. Native roots -70.243196, -52.709626, -6.934335mV; analytic -70.243413, -52.696211, -6.939850mV. Maximum discrepancy .01342mV. Net current slopes at native roots +.00010041, -.00028635, +.00212872 mA/cm2/mV respectively. Steady I-V slope is not a complete multidimensional stability proof.

20 trajectories: initialize gates at each root, apply +/-0.5mV voltage perturbations or leave unchanged, simulate 20s at dt .05/.025ms; separate conditioning 700pA 500ms then zero input. Both outer states persisted and recovered from each tested small perturbation, whereas middle root departed toward resting state after perturbations of either sign. Strongly conditioned cell reached -6.934335mV after 20s, net ionic current magnitude below 2e-17mA/cm2 and Na h .013208. Thus prolonged failure to recover is not merely a two-second observation or solver timestep artifact; this exact reduced model supports two locally attracting voltage equilibria under tested perturbations. No assertion of global stability or biological equivalence. Not a demonstrated learning/memory mechanism. Reproduce native-cell-equilibria.py using compiled original source MODs; JSON contains all roots and trajectories. Next evaluate whether the depolarized equilibrium persists across independently justified passive parameters and additional currents without fitting to this outcome.

### Independently motivated passive parameter sensitivity

Hunt et al. (2023) https://pmc.ncbi.nlm.nih.gov/articles/PMC10016070/ estimate Rm=32+/-5 kOhm cm2 and Cm .73–.85 uF/cm2 (mean .79) in human L2/3 reconstructed neurons; Eyal et al. (2016) https://doi.org/10.7554/eLife.16553 report approximately .5 uF/cm2 using models and nucleated patches. Applied these as a limited sensitivity exercise in the existing equivalent 10000um2 single compartment, not a transfer of whole morphology, not individual measured parameter pairs. Baseline Rm10k/Cm1, Hunt central and four corner combinations, plus cross-source Rm32k/Cm.5, unchanged active currents and geometry. Tested 28 trajectories at 100/700pA, 500ms and 2s recovery, .025/.0125ms. All seven parameter sets retain three zero-input roots; the high-voltage root shifts from -6.93mV to -4.99..-4.65mV. All seven configurations at 700pA finish depolarized at both numerical steps. At 100pA, five Hunt-like configurations also finish depolarized; baseline returns near rest, and cross-source Cm=.5 returns near rest at finer step (see JSON for step dependence). No parameter changes to the cell. Lower passive conductance associated with higher biological Rm does not fix the unwanted equilibrium under fixed active channel density. This points toward the combination of channel densities/kinetics or missing current mechanisms, rather than merely using a more human-like capacitance. Reproduce native-cell-passive-sensitivity.py; raw JSON retained.

### Candidate M-current: physiological evidence and steady-state feasibility

Halliwell (1986) https://doi.org/10.1016/0304-3940(86)90198-9 observed a slow, non-inactivating K current in surgically resected human neocortex, activating above roughly -60mV (n=9 voltage-clamped neurons, present in more than half). Simkin et al. human iPSC-derived excitatory neurons https://pmc.ncbi.nlm.nih.gov/articles/PMC7864629/ show acute M-current inhibition changes repolarization and post-burst AHP; they report that direct neuronal channel current measurements were confounded by rundown. Adult L2/3 somatic density is not established by these observations. The Wilbers aggregate K current could already contain some M contribution; independently additive current may double-count. Do not insert an arbitrary biological channel merely to remove the model's second equilibrium.

Static sensitivity using published WT Kv7.2/7.3 conductance-voltage curves from heterologous systems: https://pmc.ncbi.nlm.nih.gov/articles/PMC2375582/ (oocytes, Vhalf -39.4mV, k magnitude 9.3mV) and https://pmc.ncbi.nlm.nih.gov/articles/PMC11626135/ (CHO, Vhalf -27.4mV, k 11.4mV). The first paper's illustrative one-compartment model uses gM=1uS/cm2, **not** a measured adult cortical density. Hold original Na/K/leak steady current unchanged, add hypothetical gM*activation*(V-EK), EK -86mV, no new dynamics. At original depolarized equilibrium Na inward -0.0188225mA/cm2, K outward .0125165, leak .0063060. Compute grid maximum conductance needed to cancel inward-current lobe throughout the initial -52.69..-6.94mV region: approximately 787uS/cm2 for first activation curve, 1371uS/cm2 for second. At source illustrative 1uS/cm2 both still have three roots. These are mathematical static bounds under this particular additive model, not candidate biological densities and not sufficient to guarantee normal firing. First curve at 800uS/cm2 has one root; second still three; no tuning chosen. No kinetics, physiological calibration, or kernel change. More promising next step is examine measured Na/K steady-state overlap and independent published whole-cell channel combinations; avoid adding a large guessed compensatory conductance. Reproduce m-current-static-bound.py using Python standard library; JSON preserves both curves and all tested densities.

### Conductance-scale diagnosis: transient/steady Na overlap

Wilbers et al. 2023 Fig.5H report human somatic nucleated-patch Na peak-derived conductance density 5.9+/-0.8 pS/um2 and K 31.2+/-4.2 pS/um2 (means +/- SEM, n=17/13). They explicitly distinguish these from larger Na densities needed in their simplified single-compartment spike model. Our fixed source grid endpoint uses Na parameter114.4765 and K29.0457 pS/um2 (Na actual fully open coefficient also multiplied by temperature factor 2.3^.9). Peak-derived density is not mathematically identical to maximal open conductance. No inference of source error or selection of biological parameters from a ratio.

30 simulations, five diagnostic configurations, 100/350/700pA 500ms, 2s recovery, dt .025/.0125ms. Both direct substitution of measured-scale Na and substitution divided by model temperature coefficient remove the high-voltage zero-input root (one root remains) but also yield zero positive AP peaks at all tested currents. Reducing Na alone gives same outcome; replacing K alone with measured-scale31.2 retains three roots and failed recovery after 350/700pA. Baseline at .0125ms 700pA gives two peaks then final -6.97mV. Measured-scale raw gives zero peaks and final -70.56mV. Therefore the existing lumped compartment has a tension between excitability and stable recovery, not resolved by literal measured somatic density. Distinct channel distribution and other physiological mechanisms remain hypotheses, not authorized morphology stage yet.

Processed Na Fig3 workbook checksum verified. Extracted signed iv_ss/iv_amp fractions at each command voltage; e.g. human mean residual/peak -30mV 4.72% (n=19), -10mV 8.76%, 0mV 9.85%. Model equilibrium h fractions 4.19%, .708%, .287% at these channel voltages, respectively. These are not directly comparable because experimental iv_ss follows finite conditioning, peak normalization includes nonequilibrated activation, noise and residual leak may matter, and source exclude flag missing. Model m^3*h (fraction of maximal open coefficient) retained separately. The archives do not justify suppressing the model residual sodium current as a biological fix. Next reproduce the actual finite step time and peak normalization using a verified protocol, and investigate spatial separation of high-density spike-initiation membrane conceptually (no morphology implementation without approval). Files native-cell-density-sensitivity.py/.json and na-window-reference.py/.json.

### Sodium residual-current finite-step comparison

Verified archived 326242-channel_tools.py Na_IV simulation protocol: 25C, 2ms at -120mV then 10ms step, 0.01ms integration; source na_mech_IV uses diam10um, default section length, Ra200, cm1, ENa141mV, no voltage shift. No execution of author Python. Independent native replay over 16 commands -65..10mV, durations 10 (archive), 50 and 200ms (sensitivity), steps .01/.005ms; 96 finite trajectories, largest end/peak ratio difference .0324 percentage points between steps. Source fit script extracts kinetics/peak conductance, not directly the workbook iv_ss quantity. Experimental step length and precise residual extraction (fit asymptote vs end sample) not verified, so comparisons descriptive only.

| command mV | Human workbook mean iv_ss/iv_amp % | Model last sample at 10ms % | Model last sample at 200ms % |
|---:|---:|---:|---:|
| -50 | 15.56 | 45.40 | 24.95 |
| -40 | 10.03 | 17.57 | 13.03 |
| -30 | 4.72 | 6.59 | 6.27 |
| -20 | 6.05 | 2.85 | 2.85 |
| -10 | 8.76 | 1.24 | 1.24 |
| 0 | 9.85 | .53 | .53 |

Residual in source channel model is not uniformly excessive: near -50/-40 it exceeds processed human means, but at -10/0 it is lower. Directly suppressing residual Na cannot be justified from these data. At depolarized whole-cell equilibrium -6.93mV, model channel voltage is -16.93mV (vshift=-10mV); window current still balances outward current partly because the lumped model uses increased Na conductance density. This clarifies that the problem is not established as excessive per-channel residual at that voltage. No fit or new mechanism. Reproduce native-na-window.py in compiled original native MOD directory; archived protocol and sensitivity in native-na-window.json.
