# DS-B002 — soma + axon initial segment, pilot 1

Approved by Ruslan 2026-12-23 13:00 YEKT; biological single-cell stage, not network. DS-B001 baseline and its negative results retained. Evidence and comparison rationale: ../DS-B001/SPATIAL-EVIDENCE.md.

## Protocol
One cell, total membrane area 10000 µm², Cm 1 µF/cm², Ra200 Ωcm, Rm10000 Ωcm², fixed Na/K kinetics, ENa68/EK−86mV, shift−10mV. Single compartment versus two connected sections each nseg1, AIS cylinder 39.50 × 1.42 µm (Ostos layer III means, approximated cylindrical area 176.21 µm²; not original mean actual surface 233.10). Soma is effective lumped remaining membrane, not literal soma morphology. Preserve total area, capacitance and Na/K gbar*area budgets with assertion. Uniform two-section control; move 25/50/75% Na budget to AIS with K uniform, or move 50/75% of both budgets. Fractions are arbitrary predeclared sensitivity not human densities. Current injected at soma for 500ms after 150ms rest; 100/350/700pA; 2s recovery; steps .025/.0125ms. NEURON8.2.7 compiled original verified MODs used for B001. Measure local positive peaks, waveform and resting recovery; peak ordering not actual onset order. No optimization.

## Results
42 finite trajectories. All 21 paired somatic spike counts agree across dt. At .0125ms:

| Configuration | Peaks in soma 100 / 350 / 700pA | End Vm at 700pA | First soma minus AIS peak, 700pA |
|---|---|---:|---:|
| lumped | 11 / 3 / 2 | −6.97 mV | — |
| uniform | 11 / 3 / 2 | −6.97 mV | 0.00 ms |
| Na25 | 5 / 2 / 2 | −7.98 mV | .64 ms |
| Na50 | 1 / 1 / 1 | −10.26 mV | .82 ms |
| Na75 | 1 / 1 / 1 | −14.36 mV | 1.09 ms |
| Na50K50 | 1 / 1 / 1 | −8.48 mV | .84 ms |
| Na75K75 | 1 / 1 / 1 | −10.78 mV | 1.16 ms |

Uniform split reproduces baseline counting and recovery. Redistribution produces earlier AIS voltage peaks (not proof of AP initiation site without threshold-onset analysis), but all redistributed variants remain depolarized even after the 100pA exposure. At 700pA no model recovered, and concentration of same total channels did not increase sustained firing. First somatic spike amplitude/width change strongly; Na50 case somatic peak38.29mV, AIS peak58.94mV and soma width1.23ms. No biological validation. The hypothesis that splitting geometry and moving unchanged aggregate channel budget is sufficient to fix recovery is not supported for these conditions.

## Next
Determine charge balance and propagation onset to distinguish coupling effects from tissue-specific channel kinetics. Published human AIS subtype distributions and axonal Kv1 measurements motivate testing *different* channel physiology; do not treat rodent kinetics or fitted densities as direct evidence. No training task or network. Store code and raw JSON here.
## Pilot 2 — short stimulus, local onset and coupling

72 trajectories: six two-compartment configurations, 100/350/700 pA for 5 ms, four dt values (.025/.0125/.00625/.003125 ms), 95 ms after stimulation. Same geometry and channel budgets. Operational onset is the first crossing of +10/+20/+40 mV/ms before the first local positive peak; it does not prove the microscopic initiation site. Geometric center-to-center resistance 24.9647 MΩ matches the sum of NEURON AIS center ri (24.9420) and soma endpoint ri (.02277). Center voltage difference divided by that resistance gives axial current, positive toward AIS.

At the finest step, 350–700 pA produces positive peaks in both sections for all five redistributed configurations; uniform requires 700 pA at this pulse length. All 18 cases agree on positive peak presence across all four steps. In the redistributed cases first +20 mV/ms crossing is 0.25–0.29 ms earlier at AIS, +10 and +40 crossings likewise lead at AIS. At 700 pA during the spike, maximum AIS-to-soma axial current is about 3.86–4.52 nA across redistributed variants, versus .00092 nA in the uniform control. These are simulated currents, not human reference measurements.

After 5-ms 700-pA stimulation, Na25 and Na50K50 recover to approximately -70.23 mV within the 95-ms quiet period, while Na50, Na75, Na75K75 remain depolarized (-16.94, -21.29, -16.13 mV). Na50K50 at 350 pA crosses a numerically sensitive basin boundary: the coarsest .025-ms step remains depolarized (-14.38 mV), while all three finer steps recover (-70.22 mV). This is a limitation, not an omitted trial. Short pulses can recover in conditions where 500-ms exposure does not; onset separation alone cannot fix sustained recovery. No quantitative human axonal onset validation yet. Raw JSON and executable probe: soma-ais-onset.json/.py.
## Pilot 3 — AIS geometry and axial resistance

88 finite simulations, 44 paired cases at .0125/.00625 ms; all paired spike counts and recovery classifications agree. Human Ostos LIII length mean +/- SD (33.4/39.5/45.6 um) and diameter mean +/- SD (1.22/1.42/1.62 um) independently crossed at Ra 200 ohm cm; mean geometry also tested Ra 100 and 300 (sensitivity only). Not sampled morphology or measured Ra. Same area and conductance budgets; Na25 and Na50K50. 700 pA somatic stimulation for 5 or 500 ms, 500 ms afterward. Both compartments must return within 2 mV of their own initial baseline.

At the finer dt axial resistance spans 12.48–39.03 MOhm. All 22 short-pulse configurations produce one somatic spike and recover; none of the 22 long-pulse configurations recover (Na25 two peaks, Na50K50 one; final soma -9.46 to -8.47 mV). AIS +20 mV/ms onset leads soma by .23–.32 ms across all tested geometry/lengths. Thus the qualitative short/long recovery distinction and onset order are robust within this bounded sensitivity grid; geometry alone does not remove sustained depolarization. No biological equivalence or optimized morphology claim. Code and raw results: soma-ais-geometry.py/.json. Next: check region-specific potassium current evidence and fit-free comparison of the published soma-axon protocol before introducing channel differences.
## Human axonal potassium reference (Mittermaier et al. 2024)

Source: https://doi.org/10.1038/s41467-024-53901-2, Figshare https://doi.org/10.6084/m9.figshare.24793218.v1. Ten relevant files downloaded and MD5 checked against Figshare metadata, including author analysis scripts; the 154 MB long-inactivation series is not yet downloaded. Raw electrophysiology traces are unavailable from this source, so these are processed experimental values. The whole-bleb recordings are from human L2/3 pyramidal axons, not necessarily AIS; data include pharmacological isolation with TTX and XE991. Published recordings at 35 +/-2 C; reported voltages uncorrected for measured liquid-junction potential -15.2 +/-0.5 mV. The source voltage coordinate must not be silently mixed with model values.

Independent aggregation (axon-k-reference.py/.json) reproduces 9 activation, 5 inactivation, 5 recovery and 5 toxin recordings. DTX-I block mean 54.63% +/-5.97 pp SEM. At 100/300/1000/3000 ms after 3s conditioning pulse, normalized recovery means 59.98/73.06/86.86/98.63%. This is aggregate axonal K current, not pure Kv1 conductance or measured AIS density. Applying the Methods distance >=50 um filter to the two processed paired AP tables gives n=13: mean half-duration 113.41% control after depol, 106.37% after 200ms hyperpol; overshoot 85.34% and 99.99%, respectively. These are relative waveform observations; do not pool with somatic data or infer memory.

Baseline comparison only (axon-k-replay.py/.json; 32 trajectories). Existing somatic aggregate channel at 35 C, same 3s +20mV and -80mV recovery sequence, a 10ms test window assumed (publication does not specify test length), original and cell vshift, both source and uniformly junction-shifted coordinates as sensitivity. No fitting. Across coordinate/shift choices the predicted recovery is 37–58%, 57–68%, ~75%, ~88%, respectively. Maximum timestep refinement difference 0.00141 percentage point across 16 pairs. Existing channel underestimates later recovery across these variants. This comparison motivates region-specific kinetics rather than arbitrary geometric redistribution, but does not establish a unique channel decomposition. First-peak window and voltage conventions need matched protocols before calibration; no changes to production cell.
## Voltage dependence, no-fit replay

Independent SciPy fits of the published processed normalized chord-conductance values (81 activation and 60 inactivation measurements; 9 and 5 records) reproduce the reported midpoint/slope: activation -6.63/24.24 mV, inactivation -43.34/12.62 mV in source voltage coordinates. Free asymptotes are empirical and not probabilities (activation low extrapolated -0.0403); a new mechanistic model must constrain its actual gates. No fit to soma or cell behavior.

168 native simulations (2 steps x 2 model shifts x 2 voltage offsets x 21 voltages). Same assumed 10-ms test window; maximum refinement difference .0265 pp. At source -30 mV activation measured 27.84%, somatic aggregate model 2–12%; at -10 mV measured 46.78%, model 9–38%. Inactivation curves can be closer in some coordinate variants, but no single variant reproduces voltage dependence and the recovery time course. These are protocol-bound differences, not a claim of identified molecular subtype. No adjustment made to the cell.