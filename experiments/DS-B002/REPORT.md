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