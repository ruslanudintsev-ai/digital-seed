# Literature and research positioning / Научная база

**Scope:** selected primary literature, not an exhaustive systematic review. Reported findings below belong to the cited authors. Digital Seed has not reproduced them.

| Primary source | Finding relevant to us | Limitation / implication |
|---|---|---|
| [Harnad (1990), The Symbol Grounding Problem](https://doi.org/10.1016/0167-2789(90)90087-6) | Symbols need grounding beyond their relations to other symbols. | Text alone cannot identify real-world referents; controlled state/action/outcome can test limited grounding. |
| [Bender & Koller (2020), Climbing towards NLU](https://aclanthology.org/2020.acl-main.463/) | Distinguishes linguistic form from meaning. | Predictive accuracy is not evidence of human-like comprehension. |
| [Ma, Wang & Chai (2025), Babysit A Language Model From Scratch](https://aclanthology.org/2025.naacl-long.46/) | Trials, demonstrations and feedback improved word learning in their setting. | Random student weights, but pretrained teacher, reward model, learned tokenizer and corpus training; not our strict regime. |
| [Wang, Liang & Manning (2016), Learning Language Games through Interaction](https://aclanthology.org/P16-1224/) | Human interaction can teach language mappings in a blocks world. | Structured logical language and actions are given. |
| [Roesler (2020), Unsupervised Online Grounding during Human-Robot Interactions](https://aclanthology.org/2020.challengehml-1.5/) | Incremental word–percept mappings. | Robot percepts are extra information inaccessible in plain chat. |
| [Lin et al. (2024), Learning to Model the World With Language (Dynalang)](https://proceedings.mlr.press/v235/lin24g.html) | Predict future observations and rewards from multimodal interaction. | Not text-only; optional offline pretraining is outside our strict regime. |
| [Côté et al. (2018), TextWorld](https://arxiv.org/abs/1806.11532) | Controlled generative text environments with state and rewards. | We start with a much smaller environment; rules reside outside the learner. |
| [Chevalier-Boisvert et al. (2019), BabyAI](https://arxiv.org/abs/1810.08272) | Grounded instruction learning with controlled sample complexity. | Fixed grammar/action vocabulary are prior structure, not acquired knowledge. |
| [Oudeyer, Kaplan & Hafner (2007), Intrinsic Motivation Systems](https://infoscience.epfl.ch/entities/publication/35c38488-2f5f-47c8-b02d-6955cde0fa43/articledetails) | Learning progress can guide exploration away from unpredictable noise. | Test against random and uncertainty-driven queries; do not equate surprise with curiosity. |
| [Chaudhry et al. (2019), On Tiny Episodic Memories](https://arxiv.org/abs/1902.10486) | Bounded replay is a useful continual-learning comparator. | Results on supervised benchmarks do not guarantee language learning. |
| [Lopez-Paz & Ranzato (2017), Gradient Episodic Memory](https://arxiv.org/abs/1706.08840) | Metrics for learning across tasks and transfer. | Task labels are assumptions; must be equal across candidates. |
| [Kirkpatrick et al. (2017), Overcoming Catastrophic Forgetting](https://doi.org/10.1073/pnas.1611835114) | Regularization that protects important weights. | Later comparator, not necessary in first minimal experiment. |
| [Lake & Baroni (2018), Generalization without Systematicity (SCAN)](https://proceedings.mlr.press/v80/lake18a.html) | Held-out composition exposes memorization. | Do not preprogram operator semantics in the tested learner. |
| [McCauley & Christiansen (2019), Language Learning as Language Use](https://doi.org/10.1037/rev0000126) | Incremental chunk learning from language input. | Motivates dynamic chunking; not proof of semantic grounding. |
| [Warstadt et al. (2023), BabyLM Challenge](https://aclanthology.org/2023.conll-babylm.1/) | Data-efficient language modeling using bounded corpora. | Static corpus training violates our interaction-only starting condition. |
| [Gama et al. (2009), On evaluating stream learning algorithms](https://doi.org/10.1145/1557019.1557060) | Predict first, score, then update. | Supplement with frozen tests and retention probes. |

## Synthesis

The strongest precedent for interactive word acquisition is Ma et al.; the closest feedback-driven world-model direction is Dynalang. TextWorld and BabyAI show how to build independent environments. The first prototype needs no transformer: association statistics, bounded memory, prediction error, and explicit feedback suffice to test initial acquisition. Compositional abilities remain hypotheses.

**Proposed contribution:** a transparent, strict no-learned-priors/no-external-knowledge protocol, paired comparisons and reproducible resource-limited experiments. Novelty is not established; a broader literature search and comparison are required before making a novelty claim.

## Вывод

Учиться с нуля — не новая идея. Наше отличие как исследовательского протокола: исключить даже обученный токенизатор и скрытых ИИ-учителей, фиксировать весь опыт после запуска, честно сравнить простые алгоритмы и проверить перенос на неизвестные комбинации. Знание о физическом мире из одного текстового канала не гарантируется.
