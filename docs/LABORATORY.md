# DS-E001 preparation — single-neuron laboratory

Owner approved preparation on 22 Dec 2026, not the official experiment. No network, learning, pretrained model or external services. The live laboratory is an exploratory instrument only.

## Start

Windows: from this checkout, Python 3.12 with Tkinter:
```
python -m digital_seed.laboratory
```
Select LIF, Izhikevich RS/IB or HH. Positive and negative current pulses, sustained current, off, pause, 1 ms step, parameter changes, model switch and reset. Input units differ by model. Hyperpolarizing current is not an inhibitory synapse. Every plot uses actual calculated state. HH shows voltage, gating variables and ionic currents; IZH shows recovery variable; LIF shows refractory time. The display represents simulated time, not measured biological real time.

Lab sessions store raw numerical samples and commands; export / model switch / reset / normal close export uniquely named exploratory JSON into ignored .lab-runs. Replaying the manifest through lab_session.replay reproduces samples from the same model/parameters/time step. No official experiment runner exists in this change. No official files are produced.

## Verification and limitations

```
python -m unittest discover -s tests -v
```
Preparation-only tests: exact LIF analytic decay/crossing/refractory, HH singularities and current balance, short HH comparison against an independently stepped SciPy DOP853 solver (same RHS, not independent biological validation), Izhikevich reset/short dt comparison, parameter bounds, deterministic replay and direct Tk UI control tests. Eight verified locally; no official seed sweep, parameter robustness study, hypothesis or energy benchmark. No Brian2 installed. Requires independent validation and agreed numerical gate before DS-E001. RK4 event bracketing is a candidate solver, not universally guaranteed for all inputs. UI bounds and pause on divergence are engineering limits; they are not physiological bounds.

## Official gate — not started

The [full protocol](../experiments/DS-E001-PROTOCOL.md) awaits explicit approval of reference parameter table, H1, stimuli and numerical tolerances. Native and calibrated input comparisons are separate. No experiment results or claims until approved. No paid resources.

Models: [LIF historical source](https://doi.org/10.1007/s00422-007-0190-0), [Izhikevich (2003)](https://doi.org/10.1109/TNN.2003.820440), [HH (1952)](https://doi.org/10.1113/jphysiol.1952.sp004764).
