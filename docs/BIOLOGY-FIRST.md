# Digital Seed — biology-first research programme

Decision 2026-12-22: human nervous-system development is the biological reference, not a target-specific architecture. Legacy E001–E010-C results remain unchanged and are valuable controls. The abstract experiments did not validate cognition or establish a biological mechanism. New experiments first specify a biological process and measured reference, then implement an explicit simplification, verify the numerical method, measure biological observables and uncertainty, and only afterward investigate emerging abilities. Context accuracy must not drive calibration of cell biology. Human data preferred; animal and organoid evidence must be labelled, and not conflated with human in-vivo physiology.

The detailed 11-stage development sequence and discussion history are in [Research decisions (Russian)](RESEARCH-DECISIONS-2026-12-22.ru.md).

## Three independent levels of validation (decision 2026-12-22)

The nearest major milestone is a small, quantitatively validated model of human neural tissue, not intelligence, language, or high task accuracy. Even a circuit of 24 neurons would be valuable if its documented biological mechanisms and interactions were demonstrably consistent with a specific human tissue reference. The exact size and cell composition must follow the experimental evidence; the number 24 is illustrative, not a target.

| Level | Evidence required | Example falsification |
|---|---|---|
| Mechanistic (biological) fidelity | Physiologically grounded ion-channel, membrane, synapse and cell-interaction equations; parameters and units tied to evidence; appropriate responses to perturbation | A waveform fits while channel-specific interventions produce the wrong response |
| Functional fidelity | Quantitative agreement for the defined cell class across independent donors, stimuli and recording conditions, including uncertainty and natural variability | A calibrated model matches training sweeps but fails novel stimuli or held-out donors |
| Collective fidelity | Physiologically matched cell types and connectivity; paired recordings and independent tissue/network observables including synaptic kinetics, excitation/inhibition, spontaneous dynamics and response to perturbations | Single-cell traces match but measured network dynamics or synaptic responses do not |

A passing level does not establish the next. A good output fit is neither causal proof nor proof of biological equivalence: multiple mechanisms may produce similar traces. Quantify deviations, report alternative explanations, and where available compare interventions that discriminate candidate mechanisms (e.g. measured channel-blockade or receptor perturbation responses, with protocol and model assumptions recorded).

Calibration will use population-level development data rather than individually fitting each trace to claim generalization. Freeze model, tolerances and measurement definitions before the donor holdout; also reserve stimulus protocols not used in fitting. Describe heterogeneity and donor effects without treating cells from the same donor as independent. Models of age-dependent maturation must make testable mechanistic predictions and distinguish cross-sectional age associations from actual development over time. Do not just assign unrelated age-bin parameters and describe the result as maturation. Add complexity only when justified by measured discrepancies and a testable physiological mechanism.

**Gate:** DS-B001 is currently an individual-cell audit and reference-ingestion stage. The current models are not biologically validated; voltage-conversion ambiguity is still unresolved. See [reference cohort](../experiments/DS-B001/REFERENCE-COHORT.md) and [aggregation audit](../experiments/DS-B001/AGGREGATION.md). No fitting until units are confirmed; no tissue simulation, growth, self-organization or evolution stage without evidence and separate agreement to advance. Learning and intelligence remain long-term research questions, not present success criteria.

### Русский: уточнение цели

Сначала воспроизводим не только наблюдаемое поведение клеток, но и физиологические механизмы, которые его обусловливают. Проверяем три независимых уровня: биологические причины, функциональные измерения, коллективное взаимодействие. Ближайшая большая цель — небольшой участок моделируемой нервной ткани, количественно сопоставимый с конкретной популяцией человеческих клеток и условиями измерений. Не подгоняем отдельные записи, проверяем незнакомые стимулы и независимых доноров. Учитываем естественное разнообразие, а созревание исследуем как механизм, не как таблицу возрастных коэффициентов. Сложность добавляем только по экспериментальному обоснованию. Возрастные различия поперечной выборки сами по себе не доказывают развитие во времени. Интеллект, рост и эволюция не являются ближайшими критериями успеха.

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

## First reference-validation milestone: DS-B001 (initial protocol and current status)
The original protocol proposed an Allen Cell Types Database cohort. The current primary reference is the DANDI 001281 human L2/3 pyramidal-cell dataset; Allen data remain a potential independent source. Match its current-clamp protocol and metadata; record source ID, species, tissue, cell type, temperature, stimulus amplitude/duration, sampling and license. Use existing DS-E001 numerical models as controls, and public electrophysiology/morphology or a published conductance model only as experimental reference, not as learned knowledge in the artificial organism. Predefine calibration subset and independent held-out current sweeps/cells; evaluate resting voltage, passive response, spike height/width, threshold, rheobase, F-I relationship and adaptation with explicit units, tolerances based on reference variability, numerical convergence and resource use. Tolerances must not be invented before reading the data. Report unobserved or unsupported parameters. Do not call an adult reference a developmental validation. Later add early developmental datasets and age-dependent observables.

## Primary datasets / sources
- Allen Institute, [Cell Types Database](https://celltypes.brain-map.org/overview): human adult ex vivo patch-clamp and morphology; use actual cell recordings rather than advertised capabilities.
- Eze et al. (2021), [Single-cell atlas of early human brain development](https://pubmed.ncbi.nlm.nih.gov/33723434/): early neuroepithelial/radial glial heterogeneity and developmental transcriptomic stage markers; not electrical recordings.
- Trujillo et al. (2019), [Complex oscillatory waves emerging from cortical organoids](https://pubmed.ncbi.nlm.nih.gov/31474560/): in-vitro maturation and network electrophysiology; organoids are not a whole fetal brain.
- Poirazi et al. (2003), [Pyramidal neuron as two-layer neural network](https://pubmed.ncbi.nlm.nih.gov/12670427/): compartmental CA1 modeling, not direct human developmental evidence.

## Scientific guardrails
No pretrained models/semantic knowledge, backpropagated target labels, external memory used by the learner, or built-in intellectual behavior. External biological measurement and evaluation are permitted; the organism remains locally governed and resource bounded. Preserve negative results. No paid compute, external actions, uncontrolled replication or evolutionary selection. Separate biological fidelity from behavioral measures. A successful biophysical simulation does not imply intelligence.

## Русский
Сначала проверяем биологическую достоверность отдельных механизмов, затем развитие и самоорганизацию, и только потом наблюдаем возникающие способности. Не копируем готовую архитектуру взрослого мозга и не оптимизируем её под XOR. Первый этап — сопоставление одиночной клетки с реальными измерениями человеческого нейрона, с явным разделением взрослого эталона и развивающейся ткани. Результаты прежних экспериментов не удаляются. Четыре уровня (синапс, клетка, нервная система, поколения) и межклеточная среда сохраняются. Эволюция отложена.
