# DS-E001 preparation — single-neuron laboratory

The exploratory laboratory and the official single-neuron protocol have separate owner approvals. The laboratory is not the official experiment. No network, learning, pretrained model or external services. The live laboratory is an exploratory instrument only.

## Start

Windows: from this checkout, Python 3.12 with Tkinter:
```
python -m digital_seed.laboratory
```
Select LIF, Izhikevich RS/IB or HH. Positive and negative current pulses, sustained current, off, pause, 1 ms step, parameter changes, model switch and reset. Input units differ by model. Hyperpolarizing current is not an inhibitory synapse. Every plot uses actual calculated state. HH shows voltage, gating variables and ionic currents; IZH shows recovery variable; LIF shows refractory time. The display represents simulated time, not measured biological real time. Simple mode shows the single-cell schematic and a deliberately slowed illustrative marker triggered only by recorded spike events, with Russian explanations. Scientific mode shows all numerical plots and parameters. No synaptic edges are simulated at this stage.

Lab sessions store raw numerical samples and commands; export / model switch / reset / normal close export uniquely named exploratory JSON into ignored .lab-runs. Replaying the manifest through lab_session.replay reproduces samples from the same model/parameters/time step. The official runner is separate, uses the frozen committed configuration, and never reads .lab-runs. No official files are produced by this UI.

## Verification and limitations

```
python -m unittest discover -s tests -v
```
Preparation-only tests: exact LIF analytic decay/crossing/refractory, HH singularities and current balance, short HH comparison against an independently stepped SciPy DOP853 solver (same RHS, not independent biological validation), Izhikevich reset/short dt comparison, parameter bounds, deterministic replay and direct Tk UI control tests. Eleven verified locally; no official seed sweep, parameter robustness study, hypothesis or energy benchmark. No Brian2 installed. Requires independent validation and agreed numerical gate before DS-E001. RK4 event bracketing is a candidate solver, not universally guaranteed for all inputs. UI bounds and pause on divergence are engineering limits; they are not physiological bounds.

## Official experiment (separate)

The [full protocol](../experiments/DS-E001-PROTOCOL.md), parameter table and H1 were approved on 22 December. The frozen [manifest](../experiments/DS-E001-LOCK.json) governs the official run. Native and calibrated input comparisons are separate. See the separately published report for actual results. No paid resources.

Models: [LIF historical source](https://doi.org/10.1007/s00422-007-0190-0), [Izhikevich (2003)](https://doi.org/10.1109/TNN.2003.820440), [HH (1952)](https://doi.org/10.1113/jphysiol.1952.sp004764).

## Two-neuron laboratory (DS-E002)

Open “Два нейрона · связи” in the single-cell window or run `python -m digital_seed.synapse_lab`. Pulses and moving indicators use real queued delays, actual voltage and event counts. “Пример: A вызывает импульс B” reproduces the strong fixed connection control. Toggle excitation, inhibition and disconnected control; use the 190 pA background to see firing-rate changes. Scientific mode exposes weight, delay and decay; no plasticity or recurrence yet. Exploratory traces are saved separately. [Report](../experiments/DS-E002/REPORT.ru.md).

## Ring laboratory (DS-E003)

Select “Кольцо нейронов” or run `python -m digital_seed.ring_lab`. Default is the DS-E003-B measured 6-cell, 500 pA, 5 ms configuration with additional inhibitory current edges of −50 pA. Inhibition can be set from 0 to 300 pA in the closed topology. Compare open, closed and inhibitory rings with a single 12 ms external input. Moving dots are real queued events, not pre-scripted animation. Voltage, spike counts and currents are calculated by the common core. Stops are displayed and exploratory data exported separately. [Report](../experiments/DS-E003/REPORT.ru.md). No learning or weight changes.

## Plasticity laboratory (DS-E004)

Select “Пластичность” or `python -m digital_seed.plastic_lab`. The edge thickness and graph use the actual computed weight. Run identical causal or anti-causal stimuli under STDP, Hebb or fixed controls. “Проверить реакцию” uses fresh zero-state networks with the initial and measured weights, and does not update them. Exploratory records are separate. [Report](../experiments/DS-E004/REPORT.ru.md).
