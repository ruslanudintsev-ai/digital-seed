# Digital Seed — biology-first research programme

Decision 2026-12-22: human nervous-system development is the biological reference, not a target-specific architecture. Legacy E001–E010-C results remain unchanged and are valuable controls. The abstract experiments did not validate cognition or establish a biological mechanism. New experiments first specify a biological process and measured reference, then implement an explicit simplification, verify the numerical method, measure biological observables and uncertainty, and only afterward investigate emerging abilities. Context accuracy must not drive calibration of cell biology. Human data preferred; animal and organoid evidence must be labelled, and not conflated with human in-vivo physiology.

The detailed 11-stage development sequence and discussion history are in [Research decisions (Russian)](RESEARCH-DECISIONS-2026-12-22.ru.md).

## Roadmap, reference and observable
| Level | Starting observable and evidence | Scope limit |
|---|---|---|
| Membrane | Resting potential, action-potential waveform, input resistance, rheobase, firing-rate curves and adaptation from human patch-clamp data | Same cell class, temperature and protocol; HH squid parameters not a human reference |
| Neuron | Passive cable attenuation, nonlinear branch integration, propagation and morphology | Do not assign branches to semantic categories |
| Synapse | Reversal potential, latency, conductance kinetics, short/long-term plasticity | Distinguish physiological synapse from rule-only approximation |
| Cellular environment | Extracellular signal release, diffusion, uptake and decay, glia-neuron coupling | Mass balance, units, bounds; not an arbitrary learning-rate multiplier |
| Metabolism | Resource demand/recovery and explicit energy accounting | Dimensionless proxies not watts/joules without calibration |
| Development | Cell lineage transitions, migration, neurite growth and connection turnover | Developmental state is not learned knowledge |
| Nervous system | Spontaneous activity, E/I balance, network maturation and plasticity | Compare measured developmental recordings where compatible |
| Life cycle | Maturation, rest and spontaneous network dynamics | No "sleep" label without functional evidence |
| Genetics | Bounded inherited developmental rules, no acquired weights or knowledge | Evolutionary selection paused; separate authorization for major transition |

## First reference-validation milestone: DS-B001 (protocol, no experiment yet)
Select a documented adult human cortical neuron class and a small cohort from Allen Cell Types Database. Match its current-clamp protocol and metadata; record source ID, species, tissue, cell type, temperature, stimulus amplitude/duration, sampling and license. Use existing DS-E001 numerical models as controls, and public electrophysiology/morphology or a published conductance model only as experimental reference, not as learned knowledge in the artificial organism. Predefine calibration subset and independent held-out current sweeps/cells; evaluate resting voltage, passive response, spike height/width, threshold, rheobase, F-I relationship and adaptation with explicit units, tolerances based on reference variability, numerical convergence and resource use. Tolerances must not be invented before reading the data. Report unobserved or unsupported parameters. Do not call an adult reference a developmental validation. Later add early developmental datasets and age-dependent observables.

## Primary datasets / sources
- Allen Institute, [Cell Types Database](https://celltypes.brain-map.org/overview): human adult ex vivo patch-clamp and morphology; use actual cell recordings rather than advertised capabilities.
- Eze et al. (2021), [Single-cell atlas of early human brain development](https://pubmed.ncbi.nlm.nih.gov/33723434/): early neuroepithelial/radial glial heterogeneity and developmental transcriptomic stage markers; not electrical recordings.
- Trujillo et al. (2019), [Complex oscillatory waves emerging from cortical organoids](https://pubmed.ncbi.nlm.nih.gov/31474560/): in-vitro maturation and network electrophysiology; organoids are not a whole fetal brain.
- Poirazi et al. (2003), [Pyramidal neuron as two-layer neural network](https://pubmed.ncbi.nlm.nih.gov/12670427/): compartmental CA1 modeling, not direct human developmental evidence.

## Scientific guardrails
No pretrained models/semantic knowledge, backpropagated target labels, external memory used by the learner, or built-in intellectual behavior. External biological measurement and evaluation are permitted; the organism remains locally governed and resource bounded. Preserve negative results. No paid compute, external actions, uncontrolled replication or evolutionary selection. Separate biological fidelity from behavioral measures. A successful biophysical simulation does not imply intelligence.

## Русский
Сначала проверяем биологическую достоверность отдельных механизмов, затем развитие и самоорганизацию, и только потом наблюдаем возникающие способности. Не копируем готовую архитектуру взрослого мозга и не оптимизируем её под XOR. Первый этап — сопоставление одиночной клетки с реальными измерениями человеческого нейрона, с явным разделением взрослого эталона и развивающейся ткани. Результаты прежних экспериментов не удаляются. Четыре уровня (синапс, клетка, нервная система, поколения) и межклеточная среда сохраняются. Эволюция отложена.
