# DS-B001: full cohort ingestion, provisional report

23 December 2026. Frozen archive: https://doi.org/10.48324/dandi.001281/0.251110.1752. Published study: https://doi.org/10.7554/eLife.100390.3.

- 457/457 recordings downloaded, 12,059,214,392 bytes; 98 distinct subject keys (not necessarily 98 distinct patients in the original study).
- All 457 feature manifests produced; zero ingest errors. All 457 official SHA-256 checks match the locally computed feature-manifest hashes; zero missing or mismatched entries. See cohort-integrity.json. This confirms byte integrity, not correctness of biological metadata.
- Frozen donor-level partitions: development 319 recordings / 70 subject keys; pilot excluded 26 / 4; holdout 112 / 24. All seven age groups represented in development and holdout. No holdout response features were generated.
- Every recording's acquisition metadata has the signature volts, conversion 1e-12, offset 0; 10,303 arrays in total (7,069 development, 627 pilot excluded, 2,607 holdout; metadata only). This is a systematic metadata concern, not four isolated pilot files. Raw-volts interpretation remains provisional; await authoritative clarification.
- Development: 288 of 319 recordings had accepted sweeps, 31 did not. The distribution may reflect acceptance bias. No series-resistance quality equivalence to the original study established.

## Exploratory development only

Age groups in the table are descriptive, not causal. Each row uses equal weighting among donors with available features, after averaging within each recording and then donor. Units for voltage-dependent features assume raw volts provisionally, not independently validated; AP width is time-based but depends on provisional spike detection. Do not calibrate to these numbers.

| Age group | Accepted/total recordings | Donors with accepted sweeps / total | Mean baseline (mV, provisional) | Mean AP half width (ms, provisional) |
|---|---:|---:|---:|---:|
| Infant | 41/44 | 4/4 | -61.66 | 1.543 |
| Early childhood | 20/20 | 4/4 | -65.40 | 0.795 |
| Late childhood | 40/40 | 6/6 | -66.94 | 0.934 |
| Adolescence | 38/44 | 8/8 | -66.74 | 0.838 |
| Young adulthood | 51/56 | 13/14 | -68.71 | 0.676 |
| Middle adulthood | 28/36 | 10/13 | -67.69 | 0.780 |
| Late adulthood | 70/79 | 21/21 | -68.15 | 0.676 |

The observed longer AP width in the infant group is a descriptive pattern, not a mechanism of maturation or proof of developmental change. Only four infant donors contribute; age, donor health and recording selection can confound the comparison. Baseline is prestimulus voltage, not necessarily resting potential. Full per-feature sample sizes and quantiles are preserved in cohort-summary-provisional.json. No model fitted, no accuracy claims, no network experiments.

## Reproduce

Use the frozen cohort-split.json, downloaded NWB files, and established commands in AGGREGATION.md:

    python -m digital_seed.dandi_ingest DATA_DIR --workers 2
    python -m digital_seed.dandi_integrity DATA_DIR --workers 2
    python -m digital_seed.dandi_summary DATA_DIR summary.json

The first two commands resume interrupted work; no data should be overwritten based on inferred units. The summary rejects non-development response features. All hashes are confirmed in cohort-integrity.json; continue biological calibration only after source-unit clarification and a separate protocol/quality review.