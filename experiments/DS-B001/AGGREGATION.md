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
