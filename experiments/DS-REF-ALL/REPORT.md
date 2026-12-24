# DS-REF-ALL — published unsupervised feature combination learning

Tamosiunaite, Tetzlaff & Wörgötter (2024), https://doi.org/10.1371/journal.pcbi.1011926. Publisher supplement S1 Code Repository https://doi.org/10.1371/journal.pcbi.1011926.s003 downloaded from PLOS; ZIP SHA256 9e2023ba942d95682fb217ce827385c86931f51c722191a54a7b0b036ca45838. Source file ALL_rule_two_inputs_histograms_Figs_4B_and_5.py SHA256 12dd070a36782bbaab892eee6592e80a4c61757bb69b223b093b04f30c9a9857. Source kept separately, no redistribution of author scripts.

Replay selected default two-input scenario of the published annealed linear learning (ALL) rule. 10 independently seeded source executions and 10 paired no-annealing controls. 26,500 observations per run; first 25,500 learning, final 1,000 frozen test. Raw inputs are noisy nonnegative amplitudes (means 1 and 1.2, SD .1); probability of both active is .1764 (about 30% of each input's active episodes). The script uses a weighted sum, saturating response, local input-dependent weight growth and a decreasing learning rate triggered by response. No desired output labels are used during training. The test classifies conjunction versus single input, using the author's response threshold .5. This is a rate model, not a physiological dendrite or a context learner.

Original parameters unchanged in baseline; no-annealing control sets only anneal=.0 in memory. RNG supplied by wrapper (seeds 1–10); plots suppressed for speed; unused Windows-only winsound module stubbed for WSL. Python 3.12, NumPy1.26.4, Matplotlib3.7.5, SciPy1.17.1. Deprecated NumPy scalar conversions produced warnings but completed. Same seed yields same input counts across each pair. Per-run count-derived accuracy independently agrees with source errors, weights verified frozen over last 1000 observations; all trajectories finite.

| Condition | Accuracy | False positives | False negatives | Mean response both / single |
|---|---:|---:|---:|---:|
| Published ALL | 99.99% (9999/10000) | 0% | 0.056% (mean seed rates) | 0.77184 / 0.07945 |
| Without annealing | 17.18% (1718/10000) | 100% | 0% | 1.0 / 1.0 |
| Always single (class prevalence) | 82.82% | 0% | 100% | not applicable |

Balanced accuracy (mean per-seed) 99.972% vs 50% in no-annealing condition. ALL final learning rate ranged 5.53e-183 to 1.83e-149 from .0005; effectively frozen, not evidence of continuing adaptability. The control does not represent all Hebbian rules; it is a narrow ablation of ALL, not a comparison to BCM/Oja. Without attenuation weights grow and response saturates. This establishes a reproducible local unsupervised selectivity mechanism in the particular published stimulus distribution, not novelty in Digital Seed. Next: reproduce three-input/network cases and ask whether selectivity can remain stable while learning new features. No hidden context or dendritic specialization proven here.

Reproduce from extracted supplement code_for_figures directory, using environment from DS-REF-DENDRITE/environment.txt: `python /path/to/replay_all.py /path/to/replay-all.json`. JSON contains raw per-seed metrics and seed1 trace NPZ includes source recording array (input, rate, weights, labels for evaluation only, response). Wrapper uses source script executed separately. No paid resource used.
