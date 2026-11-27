# Cost-Aware Routing Across Heterogeneous Local Model Tiers on Fixed-VRAM Hardware

Working paper (draft). Numbers live in `RESULTS.md`; this file is the narrative.
Cycle-2 live numbers are marked `[pending]` until `harness/run_cycle2.ps1` finishes.

## Abstract

Routing frameworks in production sit behind elastic, homogeneous serving stacks:
when a request is hard, more compute is bought. The deployment this paper studies
has no such option. A single consumer GPU with ~4 GB of VRAM must host a small
stack of *architecturally different* local models - a dense 3B transformer, a
8B dense model sharded across six files, and a 9B hybrid SSM/attention model
sharded across seven - and only one of them fits at a time. Under that budget
the question is not "which model is best" but "which model should answer *this*
query, given that a bigger model is both slower and may not fit".

We build MJØLNIR, a per-query router over three such tiers on real hardware,
and we measure it against the oracle that sees every tier's output in hindsight.
The measurement turned out to be the hard part: on our first cycle the quality
metric that defines "correct" was sensitive to output *format* (it required a
literal `Answer:` line and scored programs by identifier overlap with the
reference solution), so the oracle collapsed onto the cheapest tier and the
apparent routing headroom was an artefact of the metric. We therefore rebuild the
measurement - format-neutral answer extraction plus execution-based scoring of
generated programs against per-task unit tests - and replace an eval set that
turned out to contain only 20 distinct items repeated under cosmetic suffixes,
with 180 distinct items whose gold answers and unit tests are generated and
self-checked at build time.

On the first live data set, re-scored under the repaired metric, the conclusion
*changes*: the tier that looked worse than the cheapest one on reasoning turns
out to be the better one (0.600 vs 0.400). On a fresh, 180-item live cycle the
oracle gap is large (0.718 for random routing vs 0.927 for the oracle on the
held-out split), and the best implementable policies are a cascade gated on a
task-specific verifier (82.4% of the gap) and a cost-aware learned router
(~96% of the oracle quality at ~1.2x the oracle cost) - while a cheap-feature
classifier captures only 35.3% and a hand-written heuristic is *worse than
random*. We also report what the repair costs: a cascade gated on a surface
confidence signal collapses to "always cheapest", which is the honest reading of
the cycle-1 result.

## 1. Motivation

Almost all efficient-inference work assumes elastic compute. The deployment
motivation for local, personal-scale inference inverts that assumption: the
memory budget is fixed and small, the models are already on disk, and the
interesting question becomes *orchestration* - which of several heterogeneous
models should serve a given query when you cannot have them all resident, and
when the models differ in architecture rather than only in size.

Our testbed is a real instance of that setting: one NVIDIA T500 (4 GB VRAM
class) hosting three tiers whose measured bottlenecks differ fundamentally
(turbo: GPU matmul-bound; vector: dequant/CPU-IO-bound with weights mostly
off-GPU; ultra: hybrid SSM with high variance). This is a setting most routing
papers have to simulate, because they vary only parameter count and because they
can afford elastic serving.

## 2. Testbed

| tier | model | architecture | native ctx | measured at eval ctx 2048 |
|---|---|---|---|---|
| turbo | qwen2 3B (single file) | dense 36L | 32768 | 25.4 s avg, 6.24 tok/s |
| vector | qwen3 8B (6 shards) | dense + YaRN 4x | 131072 | 36.0 s avg, 4.09 tok/s |
| ultra | qwen35 9B (7 shards) | hybrid SSM128 + full-attn/4 + MTP1, YaRN 4x | 1048576 | 55.4 s avg, 3.06 tok/s |

The native contexts do not fit concurrently on a 4 GB card, so the evaluation
uses a uniform operating point (`-c 2048 -b 256 -ub 256 -t 4 -tb 4 -np 1`,
temperature 0, `n_predict` 128) and runs one tier resident at a time. That
concession is itself part of the setting: the memory budget is what forces the
sequencing, and the router's job is to decide which tier to pay for.

Details, including the failure log (ultra's untested long-prompt prefill path,
vector's sequential-only residency), are in RESULTS.md.

## 3. Formalization

*Tiers* `M = {m_1..m_k}` with measured cost `c_i` (here: end-to-end latency,
which folds in both generation throughput and any tier-switch cost) and
per-query quality `q_i(x)`. *Budget* `B`: a hard memory ceiling that in
practice means only a subset of tiers is resident, so tier choice also implies
a residency cost. *Router* `r(x) -> i`, chosen before generation and cheap
relative to generation. *Objective*: maximise quality subject to a latency
budget (the curve in RESULTS.md), equivalently minimise cost subject to a
quality floor. *Oracle*: for each query, the tier that maximises quality, ties
broken by the cheaper tier - the ceiling any router can reach.

## 4. Methods

### 4.1 Quality metric (the part that had to be fixed first)

Quality is task-specific correctness, and the details decide the paper:

* the model's own conversation continuation is trimmed (the tiers are
  completion-style models; after answering they keep generating the next turn);
* the final answer is extracted from any surface form and compared to the gold
  answer semantically;
* generated programs are **executed** against per-task unit tests, so
  correctness is behaviour rather than resemblance to the reference solution.

Section 5.2 of SPEC.md records why the previous metric was not defensible, and
RESULTS.md section 2.1 shows the size of the effect on live data.

### 4.2 Routers

1. *Heuristic* (floor): route on prompt length and code/reasoning keywords.
2. *Cascade*: start at the cheapest tier, escalate on a cheap signal. Two
   gates are reported - a surface confidence proxy, and a task-specific
   verifier (execute the unit tests for code, require a well-formed answer for
   QA). Every attempted tier is paid for.
3. *Learned*: logistic regression over seven cheap prompt features (lengths,
   keyword counts, digit/bracket ratios) trained on the oracle labels of the
   training split. Deliberately tiny: it must not defeat the cost it saves.
4. *Cost-aware learned router*: instead of classifying the oracle tier, model
   `P(correct | x, t)` over (prompt features, tier one-hot, prompt-type x tier
   interactions) and route with a cost penalty, sweeping the penalty to trace
   the quality/cost frontier.
5. *Oracle* (ceiling) and *random* (floor sanity check).

## 5. Results

See RESULTS.md for the full tables. Headline findings on live hardware:

* **the repaired metric reverses the cycle-1 ranking.** On the cycle-1 prompts
  re-scored under v2, reasoning goes from turbo 0.525 / ultra 0.258 (a
  formatting artefact) to turbo 0.400 / ultra 0.600. On the fresh cycle-2
  prompt set (60 distinct tasks per slice) ultra passes 96.8% of the code
  unit tests against turbo's 65.9%, and wins reasoning 0.817 vs 0.783.
* **the oracle gap is large.** On the held-out split: random routing 0.718,
  oracle 0.927. The cycle-1 metric made the same comparison look like
  0.574 -> 0.722 with almost no achievable headroom.
* **the best implementable policies are the verifier-gated cascade and the
  cost-aware learned router**, not the cheap-feature classifier: the verified
  cascade captures 82.4% of the oracle gap (0.890 at 35.0 s), the cost-aware
  router reaches the same quality for 30.7 s (lambda = 0.1, selected on the
  training split against a budget of 1.2x the train oracle cost), while a
  classifier over the *oracle tier* captures only 35.3% because it mostly
  learns the 81%-turbo prior. How the learned router is formulated matters
  more than its features: modelling `P(correct | x, t)` and routing with a
  cost penalty is what unlocks the gap.
* **a heuristic router can be worse than random** (-130% of the gap): routing
  mid-length prompts to vector, the weakest tier on code (0.143), loses to
  uniform routing. Under a fixed memory budget a router needs the *measured*
  tier profile, not just prompt features.
* **eviction is not free, but it is cheap here**: only one tier fits in the
  4 GB card, and making a tier resident costs 3.9 s (turbo) / 11.3 s (vector) /
  11.3 s (ultra). Charging that per escalation moves the verified cascade from
  34985.9 ms to 38329.6 ms at unchanged quality (+9.6%).
* live cycle-2 numbers on 180 distinct items: 540/540 tier-runs successful,
  zero errors (2026-11-11).

## 6. Discussion

*Why the metric was the story.* With three tiers whose outputs differ mostly in
style, any metric that touches style will decide the experiment. Our first
cycle produced a clean, publishable-looking table whose main conclusion
("route everything to the cheapest tier") was a property of the metric.

*Where routing still fails.* The oracle-tier classifier is the weak link: with
126 training rows and an oracle label distribution dominated by one tier, the
classifier has little to learn from, and its feature ablation is a mild
negative result (length-only beats the full 7-feature set). The two policies
that do well - the verifier-gated cascade and the cost-aware pair model - both
exploit structure the oracle-tier classifier does not have: a task-specific
verifier (unit tests) and an explicit per-tier correctness probability with a
cost term.

*Memory-eviction robustness.* Only one tier is resident at a time, so tier
switching is a real cost that the latency measurement alone does not include.
We measured it (`harness/measure_switch.ps1`): making a tier resident takes
3.9 s (turbo), 11.3 s (vector) and 11.3 s (ultra) at the evaluation operating
point. Charging that per escalation moves the verified cascade from 34985.9 ms
to 38329.6 ms at unchanged quality (0.890, 82.4% of the oracle gap): eviction
degrades routing *gracefully* here, but only because the models are small
enough to load in seconds and there are three of them. The v2 run also shows
the cost profile itself is prompt-dependent (vector went from 36.0 s to 49.6 s
on the harder v2 prompt set), which matters for any budget-aware router.

*Judge validation.* The tiers cannot serve as judges, whether through
`/completion` (ultra spends its verdict budget on a `<think>` trace; turbo's
verdicts contradict their own explanations; agreement 0.543, kappa 0.239) or
through the chat endpoint (29/60 parsable verdicts, kappa 0.009 on the parsed
subset). Both negative results are in RESULTS 2.5/2.5b. An external
OpenAI-compatible grader backend is implemented but needs an API key, so no
external-grader agreement number is claimed.

*Next cycle.* (i) run that external grader on the committed oracle data;
(ii) more than three tiers and a real eviction schedule. The on-policy cascade
evaluation has since been completed (RESULTS 2.4c): the live path matched the
off-policy tier choice on 54/54 prompts at identical quality.

## 7. Related work

Model cascades and early-exit networks route between models of increasing cost
using a cheap confidence signal; mixture-of-depths and adaptive-depth
inference vary compute within a model. Our framing differs in two ways: the
action space is *architecturally* heterogeneous (dense vs hybrid SSM) rather
than a size ladder, and the budget is a hard memory ceiling that forces
eviction, so the routing decision is entangled with residency.

## 8. Limitations

* three tiers is a small action space - instantiated at k=3, extensible;
* the eval set is 180 short items; a judge-based secondary metric is
  implemented but local judges failed to validate the primary metric, so the
  execution/semantic metric stands on its own (RESULTS 2.5/2.5b);
* the tiers are completion-style models served through `/completion`, so
  outputs are noisier than a chat-tuned serving stack would produce.

## 9. Reproducibility

See README.md. One command per tier for collection (`harness/run_cycle2.ps1`),
then `scoring/score.py`, `router/learned.py`, `analysis/make_plot.py`; unit
checks run without a GPU (`python tests/test_mjolnir.py`) and in CI.
