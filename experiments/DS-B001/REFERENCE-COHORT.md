# DS-B001 — reference cohort, provenance and validation plan

Source: Tóth and Szöts, DANDI 001281 version 0.251110.1752, DOI https://doi.org/10.48324/dandi.001281/0.251110.1752, public catalog licenses CC0-1.0 / CC-BY-4.0 as declared. Publication: https://doi.org/10.7554/eLife.100390.3. Frozen catalog: 457 assets, 98 distinct subject keys, 12,059,214,392 bytes. Data are current-clamp recordings from human L2/3 pyramidal cells in ex vivo surgical samples, not a general brain or embryonic sample. Published tables and record-level data are distinct evidence.

## Four initial pilot recordings
All four selected assets arrived intact by expected size; SHA-256 in human-reference-all-four-provisional.json. All show voltage data conversion=1e-12, offset=0, unit=volts, description "Vm (Volt)"; raw data near −0.07, consistent in scale with published human resting potentials only if interpreted as V. Per NWB specification (https://nwb-schema.readthedocs.io/en/latest/format.html), physical voltage is raw*conversion+offset. Thus formally declared units contradict the physiological scale. No author confirmation or source acquisition files available yet. **Do not silently correct or use this dataset as a calibration target until resolved.** Preserve raw, metadata, and exploratory derived features separately. The published article provides independent aggregate context but cannot establish the exact per-file conversion.

| Pilot cell | Age (years) | Accepted 800 ms nonzero steps | Baseline mV* | Input R MΩ* | Operational tau ms* | First detected spike step pA* |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 62 | 11 | -70.18 | 224.62 | 8.99 | 80 |
| 2 | 36 | 21 | -67.83 | 92.16 | 7.36 | 200 |
| 3 | 62 | 21 | -71.17 | 89.80 | 5.46 | 200 |
| 4 | 60 | 19 | -68.00 | 107.78 | 6.86 | 180 |

*Provisional raw-volts interpretation. Baselines averaged across steps; resistance and tau averaged across negative steps; first step with detected peak above 0 mV, not infinite-duration rheobase. Four cells are not a representative population. Cell 1 and cell 3 have the same age but very different estimated resistance. At 240 pA cells 2/3/4 give 3/3/4 spikes vs fixed LIF 37.

## Cohort split, now locked before wider inspection
All four pilot donors excluded from both development and holdout. Other 94 donor keys split deterministically by seeded SHA-256 ranking, 24 holdout and 70 development. All recordings from a donor stay together. No reassignment based on observed performance. Catalog and split in cohort-split.json. Age stratification not guaranteed by hash; report actual group distributions and missing/ambiguous ages, cortical region and record quality if available. The published age groups remain the reference definitions. Holdout may be inspected for file integrity, units and coverage but not used to adjust model parameters or acceptance thresholds, and no holdout performance until calibration is frozen.
## Study-level descriptive reference (from Tables 1–2)
The study provides seven age-group means/SD; they are not acceptance bands or population minima/maxima. Infant RMP ~-60.64±9.86mV, tau 23.88±14.7ms, resistance 257.25±188.06 MΩ; young adult RMP -68.69±5.54mV, tau 8.76±6.33ms, resistance 70.45±46.9 MΩ; older adult RMP -67.05±7.86mV, tau 10.39±6.63ms, resistance 81.14±46.36 MΩ. AP half-width infant 1.68±0.71ms, young adult 0.76±0.27ms, older adult 0.74±0.38ms. Exact stimulus and measurement definitions must match before comparing; adaptation index implementation in article not identical to ours. This is strong motivation for cell diversity and maturation, not a causal developmental model.
## Next
Use a bounded resumable pipeline, do not load all 12 GB into RAM, independently verify conversion using any available source metadata/author clarification, retain data provenance and limitations. No parameter fit, no model edits, no paid compute, no expansion of the neural system. The four pilot snapshots already reveal biological mismatch, not a definitive validation result.

See [Aggregation and unit audit](AGGREGATION.md) for the reproducible development-only summary and measurement caveats.
