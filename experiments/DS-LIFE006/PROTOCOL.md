# DS-LIFE006 — bounded temporal feasibility gate

Question: does six-pair temporal context contain sufficient predictive signal in
the exact NEURON HMM family to justify designing a later learner? This is an
evaluator-only gate, with no learner, training, core or private state. CTW and
tree implementation, transfer and architectural comparisons are outside scope.
The prior NEURON proposal cites CTW (Willems et al.); POPPER identifies pooled
counts as a competing explanation. This gate isolates the available temporal
signal against a position- and input-conditioned oracle.

## Preregistered design

Use only dev seeds 910001, 910002, 910003, 910004, once each. No test seeds,
selection, tuning, replacement or threshold changes. Each seed defines one
five-state system. For x=0 then x=1, draw rows in state order, each row from
five independent Gamma(0.3,1) draws normalized by their sum. Then draw five
Beta(0.4,0.4) emission probabilities in state order. Use Python's
random.Random.gammavariate and betavariate. Each independent RNG is seeded by
the big-endian integer of SHA-256 of UTF-8 `{seed}:{label}`, with decimal seed
and labels `structure-v1`, `C-input-v1`, `C-state-v1`, `C-emission-v1`.
The single independent C probe per world has 6 orientation pairs then 128
scored pairs. C has independent Bernoulli(0.5) inputs. Draw initial state
uniformly via randrange(5), then for each event draw x from the input stream,
sample the next state from row T[x][state] using one uniform draw and cumulative
probabilities, then sample y from that state's emission using one uniform draw.
No realized hidden state is returned or scored.

The exact full filter starts uniform before event 0. For each event, predict
from q=bT[x], p=sum(q[j] e[j]), then condition on the revealed y. The
no-history oracle starts at the uniform state law and propagates the marginal
using (T[0]+T[1])/2 once per preceding position, then conditions on current x
via T[x]. For the six-pair oracle at scored position t, start at the exact
unconditional marginal before event t-6, process only pairs t-6 through t-1,
then predict using current x. A uniform start at that window boundary is a
fixed sensitivity diagnostic. All predictions precede the current outcome.

At each of the same 128 positions, score each prediction r by binary cross
entropy H(p_full,r) in bits, where p_full is the exact causal full posterior
predictive probability. Average equally over positions within world, then
equally over four worlds. This is a conditional expected loss given the
observed prefix, not a realized-y loss. The full filter is diagnostic.
The gate passes iff mean [loss(no-history) - loss(six)] >= 0.03 bits and
at least 3 of 4 world gains are strictly positive. Report all worlds, the
full-minus-six loss gap and uniform-prior sensitivity. A failure stops this
protocol. A pass permits only a recommendation for a new preregistered design.

## Reproduction and bounds

Use standard library only, one process, at most 60 CPU seconds and 128 MiB
peak RSS. Record CPU, wall and process peak RSS, with energy NOT_MEASURED.
Run synthetic unit tests with `python -m unittest discover -s experiments/DS-LIFE006 -p "test_*.py"`.
After committing this protocol, executable, tests and lock, run once with
`python experiments/DS-LIFE006/gate.py`. The executable verifies the lock
and clean tracked tree and records the preregistration commit in results.json.
Commit results and report separately. Git records content and ordering and
cannot independently establish absence of unrecorded runs. No independent
POPPER review is performed by the implementer.
