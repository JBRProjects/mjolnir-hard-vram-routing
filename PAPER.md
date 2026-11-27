# Cost-Aware Routing Across Heterogeneous Local Model Tiers on Fixed-VRAM Hardware

Working paper. All numbers are produced from the committed measurements in
`RESULTS.md` and checked by `analysis/verify_results.py`; this file is the
narrative. Version: 2026-11-27.

## Abstract

Given a fixed, small memory budget and locally-hosted models with very different
cost/quality/architecture profiles (dense transformer vs hybrid SSM), learn a
routing policy `r(x) -> tier` per query and measure how close it gets to the
oracle Pareto frontier — using real hardware numbers.

Production routing literature assumes elastic compute: when a query is hard,
more capacity is bought. Personal-scale local inference inverts that assumption.
A single 4 GB GPU must host a stack of models that differ not only in size but
in *architecture* — a dense 3B transformer, an 8B dense model sharded over six
files, and a 9B hybrid SSM/attention model sharded over seven — and only one of
them fits in memory at a time. We build **MJØLNIR**, a per-query router over
these three tiers, and measure it against a hindsight oracle on 180 distinct
prompts (54 held out). The measurement itself proved to be the hard part: an
initial format-sensitive quality metric made the oracle collapse onto the
cheapest tier, so we rebuilt it around format-neutral extraction and
execution-based code scoring; against a leakage-free eval set the oracle gap is
large (0.718 random vs 0.927 oracle on the held-out split).

The best implementable policy is a cascade gated on a task-specific verifier:
it captures **82.4% of the oracle gap** at quality 0.890, and a cost-aware
learned router reaches the same quality for 4.3 s less. These are modest
effects at n=54: a paired bootstrap comparison with always-ultra gives a
quality difference of +0.019 with 95% CI [−0.056, +0.093], so the cost saving
is the firmer result. We then run the cascade *on-policy* on the real hardware,
with genuine tier eviction and load costs: under greedy decoding it chooses the
same final tier as the off-policy model on **54/54** held-out prompts at
identical quality, which validates determinism and the live cost accounting
rather than the verifier model. Middle-tier escalations never succeed — the
verifier rejects every attempted vector answer under this prompting — so all
escalation traffic goes directly to the largest tier. Finally, we
explore judge-based verification as a secondary check. A bug in our kappa
computation is corrected (the reported "undefined" kappa was an artefact), and
both a completion-style and a chat-templated local judge are found unreliable
at this scale (chat judge: 29/60 parsable verdicts, kappa 0.009). An external
grader path is implemented but untested. The primary metric remains the
reviewer-checkable one: unit tests and semantic answer matching, not a model's
opinion.

## 1. Motivation

Much efficient-inference work assumes a serving cluster with reversible cost,
though not all of it — Hybrid LLM, for example, explicitly considers an
edge-versus-cloud split. Our deployment is the stricter case: the memory budget
`B` is fixed and small, the models are
already on disk, and only a subset can be resident. The interesting question is
therefore *orchestration*: which heterogeneous local model should answer this
query when paying for a bigger model also means evicting the current one?

Our testbed is a real instance of this setting: one NVIDIA T500 laptop GPU
(4 GB VRAM) hosting three tiers whose measured bottlenecks differ fundamentally —
turbo is GPU matmul-bound, vector is dequant/CPU-IO-bound with weights mostly
off-GPU, and ultra is a hybrid SSM/attention model with high latency variance.
Most routing work varies only parameter count and can afford elastic serving;
we vary architecture and charge the memory budget explicitly. This makes the
routing decision inseparable from residency, which is the distinction we want
to measure.

## 2. Related work

**LLM cascades.** FrugalGPT (Chen, Zaharia & Zou, 2023/2024) introduced learned
cheap-to-expensive chains over API models, reporting up to 98% cost reduction at
matched quality. Mixture-of-Thoughts cascades (Yue et al., 2023) escalate using
consistency across reasoning representations; AutoMix (Madaan et al., 2023)
uses self-verification and a POMDP escalation policy. Our cascade is similar in shape
but different in what it pays: tiers are local models behind one HTTP server
interface, and escalation requires evicting a resident model and loading the
next one, a cost we measure directly (3.9 s / 11.3 s / 11.3 s). Our stopping
rule is task-specific and executable for code — the tier's output must pass the
task's unit tests — rather than a learned quality estimator or answer
consistency.

**Model routing.** RouteLLM (Ong et al., 2024/2025) trains routers from human
preference data to choose between a strong and a weak model; Hybrid LLM (Ding
et al., 2024) learns quality-aware routing between local and cloud models;
RouterBench (Hu et al., 2024) provides a benchmark with oracle and cost–quality
evaluation for multi-LLM routers. These
settings assume both models are available at call time. We show that in a
hard-memory setting the router is also a residency decision, and that a naive
router built from prompt surface features can be *worse than random* because it
ignores the measured tier profile. We also find that classifying the hindsight
oracle tier from seven cheap features captures only 35.3% of the gap, whereas
modelling per-tier correctness with a cost penalty captures 82.4%. A static
task-type table captures 73.5%, so the pair model's extra quality (+0.019) is
consistent with the review's caution that formulation may matter more than
features, but at n=54 that difference is not statistically established.

**Mixture-of-experts and sparse serving.** Sparse MoE (Shazeer et al., 2017) and
Switch Transformers (Fedus et al., 2022) route computation *inside* a model,
with experts selected per token or example. We route *whole models* per query
under a fixed VRAM ceiling; the tiers are architecturally heterogeneous rather
than identical experts, and the budget constrains which models are resident at
all. LLM in a flash (Alizadeh et al., 2023/2024) studies inference with limited
memory by streaming weights; we instead keep whole tiers on disk and make
residency a routing decision.

**Speculative decoding.** Speculative decoding (Leviathan et al., 2023; Chen et
al., 2023) uses a small drafter and a large verifier at token granularity to cut
latency without changing the output distribution. Our work is query-level
routing with no verification of the large model's tokens. The two are natural
complements, and we return to this in Future Work.

**Measurement and judge reliability.** Our negative judge results echo a
broader caution about model-as-judge evaluation: instruction-following is not
the same as verdict quality. We make that concrete by reporting agreement and
Cohen's kappa against a primary metric that a reviewer can recompute without
trusting any model.

> References are listed at the end; bibliographic details should be verified
> against the final venues before submission.

## 3. Method

### 3.1 Testbed and tiers

All three tiers are served by the same engine (`jayvis_server.exe`) through a
uniform HTTP interface (`GET /health`, `POST /completion`, and
`POST /v1/chat/completions`) on ports 8080/8081/8082. The evaluation operating
point is identical for every tier and every cycle:
`-c 2048 -b 256 -ub 256 -t 4 -tb 4 -np 1`, temperature 0, `n_predict` 128; one
tier resident at a time. Native contexts are larger (32k / 128k / 1M) but do
not fit concurrently on this card.

| tier | model | architecture | native ctx | avg latency (s, v2) | avg tok/s (v2) |
|---|---|---|---|---|---|
| turbo | qwen2 3B, single file | dense 36L, matmul-bound | 32,768 | 20.3 | 6.54 |
| vector | qwen3 8B, 6 shards | dense + YaRN 4x, dequant/IO-bound | 131,072 | 49.6 | 2.67 |
| ultra | qwen35 9B, 7 shards | hybrid SSM128 + full-attn/4 + MTP1, YaRN 4x | 1,048,576 | 49.9 | 2.59 |

The v2 prompt set is harder than cycle 1 for the big tiers (vector 49.6 s vs
36.0 s); latency is prompt-dependent and must be measured, not assumed.

### 3.2 Formalization

Tiers `M = {m_1..m_k}` have measured cost `c_i` (end-to-end latency, folding in
generation and tier switching) and per-query quality `q_i(x)`. The budget `B`
is a hard VRAM ceiling that permits only a subset of tiers to be resident, so a
tier choice implies a residency cost. A router `r(x) -> i` is chosen before
generation and must be cheap relative to generation. The objective is to
maximise quality subject to a latency budget, equivalently minimise cost at a
quality floor. The **oracle** picks, in hindsight, the cheapest tier achieving
maximum quality; the **random** policy is a sanity floor. Oracle-gap capture is
`(Q_policy - Q_random) / (Q_oracle - Q_random)`.

### 3.3 Measurement harness

- **Offline oracle collection** (`harness/run_cycle2.ps1`, `harness/run_oracle.py`):
  bring one tier up, run all 180 prompts, record raw completion, latency and
  engine timings, kill the tier; merge into `harness/oracle_v2.jsonl`. The v2
  cycle produced 540/540 successful tier-runs, zero errors (2026-11-11).
- **Switch-cost measurement** (`harness/measure_switch.ps1`): time process
  launch to `/health` 200 at the evaluation operating point; recorded in
  `harness/switch_cost.json`.
- **On-policy cascade** (`harness/run_cascade.py`, `harness/run_cascade.ps1`):
  make turbo resident, generate, run the verifier on the *generated* output; on
  rejection, kill the resident tier, load the next, measure the load time,
  generate and verify again; ultra is a forced fallback. Per-request records
  include every tier attempted, its generation latency, measured load time,
  verifier verdict and metric-v2 quality, plus the reset-to-turbo cost before
  the next request.
- **Reproducibility**: raw data and scores are committed (`DATA.md`);
  `analysis/report.py`, `analysis/report_cascade.py` and
  `analysis/verify_results.py` regenerate and check every published number.
  Mock modes exercise the full pipeline in CI without a GPU and are labelled so
  they can never be mistaken for results.

### 3.4 Quality metric v2

The first metric required a literal `Answer:` line and scored code by
identifier overlap with a reference program. Both measured *format*, not
correctness, and the oracle collapsed onto turbo. Metric v2:

1. trim the model's own conversation continuation (`Human: ...`) before
   scoring — tiers are completion-style models and keep talking after answering;
2. extract the final answer from any surface form (`Answer:`, markdown,
   `\boxed{}`, last line) and compare semantically to gold (case, punctuation,
   articles, units, thousands separators, numeric equality, short containment);
3. for code, **execute** the candidate against the task's unit tests in a
   sandbox, scoring the fraction of tests passed. `repair_code` recovers the
   longest parseable function prefix from generations that repeat the function
   and then truncate; extraction anchors on the requested function name when
   prose prefixes the code. Both fixes materially changed live scores.

The eval set was rebuilt in the same cycle: 180 *distinct* items (60 factual QA,
60 code, 60 reasoning), 126 train / 54 test with no overlap; gold answers for
reasoning, function names and unit tests for code. Test expectations are derived
by executing the reference solution at build time, and a builder self-test
fails the build if a reference disagrees with its own tests. The prior set had
only 20 distinct items repeated with cosmetic `(variant N)` suffixes, so the
split leaked.

### 3.5 Routers and cascades

1. **Random** and **heuristic** (length and task keywords) baselines.
2. **Confidence cascade**: escalate on a surface proxy (length, repetition,
   emptiness); no logits are exposed by `/completion`.
3. **Verified cascade**: for code, the task's own unit tests decide acceptance;
   for QA/reasoning, a well-formed final answer is required. Every attempted
   tier is paid for; ultra is the forced fallback.
4. **Learned classifier**: logistic regression over seven cheap prompt
   features trained on oracle labels of the training split.
5. **Cost-aware learned router**: model `P(correct | x, t)` with prompt-type ×
   tier interactions and route by `argmax_t [P(correct|x,t) - λ · c_t]`. The
   penalty `λ = 0.1` is selected on the training split against a budget of 1.2×
   training-split oracle cost.
6. **Oracle** (ceiling).

## 4. Results

### 4.1 The metric was the dominant confound

Re-scoring the same cycle-1 completions under v2 reverses a conclusion. On
reasoning, turbo led ultra 0.525 vs 0.258 under the format-sensitive metric;
under v2, ultra leads 0.600 vs 0.400. On code, execution scoring drops vector
to 0.043 (it answers in prose and never defines the requested function) and
separates turbo 0.800 from ultra 0.700. Short factual QA is saturated for all
tiers (0.75–0.98), leaving little routing headroom on that slice. A clean table
whose conclusion was "route everything to the cheapest tier" was a property of
the metric, not of the models.

On the fresh v2 set, per-task quality (all 180 prompts): code_gen turbo 0.659 /
vector 0.143 / ultra **0.968**; reasoning 0.783 / 0.550 / **0.817**; factual_qa
0.917 / 0.733 / 0.917. The oracle picks turbo on 146/180 prompts (81.1%), ultra
on 28 (15.6%), vector on 6 (3.3%) — the middle tier is rarely worth paying for.

### 4.2 Router comparison (held-out 54 prompts)

| policy | avg cost (ms) | quality | oracle-gap captured |
|---|---|---|---|
| random | 42,016.9 | 0.718 | 0.0% (floor) |
| heuristic | 41,675.5 | 0.444 | −130.1% |
| cascade (confidence gate) | 20,757.0 | 0.773 | 26.5% |
| cascade (verified gate) | 34,985.9 | **0.890** | **82.4%** |
| cascade (verified + tier switch) | 38,329.6 | 0.890 | 82.4% |
| learned (oracle-tier classifier) | 21,466.6 | 0.792 | 35.3% |
| learned (cost-aware, budgeted, λ=0.1) | 30,699.0 | **0.890** | **82.4%** |
| oracle | 25,737.3 | 0.927 | 100% (ceiling) |

The heuristic is worse than random: it routes mid-length prompts to vector, the
weakest tier on code (0.143). A router built from prompt surface features
without the measured tier profile loses to uniform routing. The classifier
mostly learns the 81%-turbo prior; the cost-aware pair model recovers the tier
structure. Its frontier (λ = 0, 0.05, 0.1, 0.2, 0.4) traces 50.4k ms / 0.872 →
37.0k ms / 0.872 → 30.7k ms / 0.890 → 23.5k ms / 0.773 → 20.8k ms / 0.773;
the selected point reaches ~96% of oracle quality for ~1.2× oracle cost.

#### Missing baselines and uncertainty

`analysis/review_baselines.py` recomputes the baselines a routing paper owes its
readers, from the committed scores only, with 10,000 bootstrap resamples
(seed 20261127). Floor Q=0.718, ceiling Q=0.927.

| policy | quality (95% CI) | avg cost (ms) | capture (%) |
|---|---|---|---|
| random (floor) | 0.718 [0.593, 0.833] | 42,016.9 | 0.0% |
| always-turbo | 0.773 [0.662, 0.880] | 20,757.0 | 26.5% |
| always-vector | 0.407 [0.278, 0.537] | 51,597.5 | −147.8% |
| always-ultra | 0.872 [0.779, 0.954] | 50,361.6 | 73.5% |
| static task rule (metadata labels) | 0.872 [0.779, 0.951] | 41,176.0 | 73.5% |
| static task rule (prompt-derived labels) | 0.872 [0.779, 0.951] | 41,176.0 | 73.5% |
| verified cascade (+ recorded switch) | 0.890 [0.806, 0.963] | 38,329.6 | 82.4% |
| oracle (ceiling) | 0.927 [0.858, 0.981] | 25,737.3 | 100.0% |

Two conclusions become more modest. Always-ultra scores **0.872 on the 54 held-out prompts**, below the cascade's 0.890 (the reviewer's ~0.90 was the all-180 mean), but the **paired** bootstrap difference is +0.019 with 95% CI [−0.056, +0.093]: the quality advantage is not established at n=54; the cost difference (38.3 s vs 50.4 s) is firmer. A static task-type table — code/reasoning → ultra, QA → turbo — also reaches 0.872 at 41.2 s, and it needs no dataset metadata because `budget_router.prompt_type` infers the type from the prompt with three regexes. The learned pair model's ~0.019 extra quality is therefore suggestive, not significant.

### 4.3 What the memory budget costs, and on-policy validation

Only one tier fits, so escalation must evict the resident model and load the
next: **3.9 s** (turbo), **11.3 s** (vector), **11.3 s** (ultra). Charging this
per escalation moves the verified cascade from 34,985.9 ms to 38,329.6 ms at
unchanged quality — **+9.6%** on the average request. Eviction degrades routing
gracefully here only because the models are small and the action space is three.

The cascade numbers above are still *off-policy*: the policy picks a tier and
we read that tier's measured latency and quality out of the all-tiers oracle.
We therefore ran the verified cascade live on the held-out split (54 requests,
zero errors). Results:

| policy | avg cost (ms) | quality | capture |
|---|---|---|---|
| off-policy cascade (gen only) | 34,985.9 | 0.890 | 82.4% |
| off-policy (+ recorded switch) | 38,329.6 | 0.890 | 82.4% |
| off-policy, normalized (gen only) | 20,416.3 | 0.890 | 82.4% |
| off-policy, normalized (+ switch) | 21,880.8 | 0.890 | 82.4% |
| **on-policy (gen only)** | **20,006.4** | **0.890** | **82.4%** |
| **on-policy (+ measured switch)** | **21,470.9** | **0.890** | **82.4%** |
| on-policy (+ reset to turbo) | 21,997.5 | 0.890 | 82.4% |

The live path picked the **same final tier as the off-policy cascade on 54/54
prompts**, with 8 escalations and byte-identical generations on the turbo path.
Under temperature 0 and a deterministic verifier that outcome is expected; it
validates determinism and the live cost accounting, **not** the off-policy
verifier model as an independent claim.

**Drift normalization.** The raw 35.0 s → 20.0 s drop is *not* a routing
improvement. The oracle was collected on 2026-11-11, the on-policy run on
2026-11-27, and the machine got faster: measured on-policy-to-recorded ratios
are 0.62× (turbo decode), 0.53× (vector/ultra decode) and 0.44× (tier loads).
Rescaling the off-policy costs by these ratios gives 20,416.3 ms / 21,880.8 ms
versus the live 20,006.4 ms / 21,470.9 ms — agreement within about 2%. This is
a diagnostic, not an independent validation: the ratios are estimated from the
same live run used for the comparison, so part of the agreement is by
construction. The current `jayvis_server.exe` is dated 2026-11-19, between the
two collection dates, and no historical hash was archived; an engine change is
a plausible cause of the speedup and cannot be ruled out. The normalized rows
are the honest policy comparison under that caveat; the raw rows are the
operating conditions of their respective days.

**The middle tier was dominated under this prompting.** Across the live run,
vector was generated on 8 requests and accepted by the verifier on **0 of 8**;
final tiers were turbo 46/54 and ultra 8/54, never vector. Every escalation
that reached vector failed verification and continued to ultra. The oracle
itself picks vector on only 6/180 prompts. As the reviewer points out, vector's
0.143 code score is a *format* failure (prose instead of a defined function) —
the same class of problem that invalidated metric v1 — and all tiers were run
through completion-style `/completion`, which penalises models tuned for chat.
We have not yet tried vector or ultra through `/v1/chat/completions` for code,
so the defensible statement is "vector failed under this prompting", not
"vector is intrinsically dominated". Under this operating point the cascade
behaves as a two-tier policy (cheap → largest).

### 4.4 Judge validation: two negative results and a bug fix

A secondary metric based on a model judge was explored. Through `/completion`,
ultra opens a `<think>` block and spends an 8-token verdict budget on reasoning
(3/24 parsable); with a 64-token budget a judgement costs ~70 s, roughly a real
query. Turbo answers immediately (35/36 parsable) but its verdicts contradict
its own explanations; agreement with the primary metric is 0.543. The report
originally said kappa was undefined. That was a **bug**: `judge_agreement`
summed all four combinations of the two marginals, which is identically 1,
instead of the two matching categories. After the fix, the same committed
verdicts give **kappa 0.239** over 35 judged tier-runs.

The engine's `/v1/chat/completions` endpoint does apply a chat template, so a
strict grader instruction is followed on short sanity prompts (4/4). Running
the chat judge on the committed oracle (turbo, 60 calls, mode `all`) produced
**31/60 unparsable** verdicts within the token budget; on the 29 parsed
verdicts, agreement was **0.448** and kappa **0.009** — chance level (turbo
0.538, n=13; vector 0.375, n=8; ultra 0.375, n=8). The whole run is replayable
offline from the cached raw replies with zero calls.

Some disagreement is informative rather than pure judge failure: the vector
tier often generates invented follow-up Q&A containing the gold word, which the
lenient semantic matcher credits but a grader correctly rejects. This exposes
a leniency failure in the *primary* metric on a slice where vector never defines
the requested program. Neither local judge is a usable secondary metric, so we
implemented an external OpenAI-compatible grader backend (key from the
environment, raw replies cached) but did not run it: no grader API key was
available, and we make no external-agreement claim. The execution/semantic
metric stands on its own precisely because a reviewer can recompute it.

## 5. Limitations

- **One hardware class.** A single NVIDIA T500 laptop GPU with 4 GB VRAM. Absolute
  latencies, load times and hence the cost frontier are hardware-specific; the
  drift normalization shows even one machine changes materially across weeks.
- **Small evaluation.** 180 distinct prompts, 54 held out; three task slices,
  with 2–4 unit tests per code item. Bootstrap CIs are wide (cascade quality
  0.890 [0.806, 0.963] vs always-ultra 0.872 [0.779, 0.954]); the paired
  difference crosses zero. The split is stratified and deterministic but
  **not group-aware**: 62 train-test prompt pairs exceed 0.8 string similarity,
  mostly from shared code/reasoning instruction templates. Near-duplicate
  families may still leak across the split.
- **Verifier is not deployable as-is.** For code, acceptance uses the dataset's
  own hidden unit tests — the same tests that score quality. A real router
  would need visible/hidden test splits or model-generated tests. For
  QA/reasoning only answer well-formedness can be checked at runtime.
- **Engine and cache confounds.** The current engine binary dates from between
  the oracle and on-policy runs and no historical hash was archived; switch
  timings were warm-page-cache, not cold-start. CPU, RAM, disk, OS and power
  plan were not recorded. Re-collecting on one day with a hashed binary is
  needed before treating the normalized cost rows as conclusive.
- **Architecture is not isolated.** The tiers differ simultaneously in size,
  family, training, quantization, context length and residency pattern; "we
  vary architecture" overclaims a controlled variable.
- **Metric tuned after seeing results.** `repair_code` and function-name
  extraction materially changed live scores and were not ablated per tier;
  ultra's 0.968 on code under a 128-token cap is unusually high. The semantic
  matcher is lenient (invented follow-up Q&A containing the gold word is
  credited) and the number of affected QA items was not quantified.
- **128-token cap.** It truncates generations and makes latency largely
  proportional to tokens emitted, so part of the measured "difficulty" cost is
  a verbosity artifact.
- **Judge reliability unresolved.** Both local judge paths failed; the external
  API path is implemented but untested, so no independent validation of the
  primary metric exists yet. The primary metric's leniency on invented
  continuations is documented but not fully repaired.
- **Domain of the cascade.** For QA/reasoning no gold is available at runtime,
  so the verifier only checks that a final answer *exists*; in the live run all
  turbo QA/reasoning answers passed, making the cascade effectively turbo-only
  on those slices. All escalations came from code.
- **Serving interface.** Tiers are completion-style models; outputs contain
  the model's own continuation and are noisier than a chat-tuned stack. The
  chat endpoint follows instructions but does not make the 3B tier a reliable
  judge.
- **Small action space.** Three tiers is an instantiation, not a general
  solution; a larger, more heterogeneous stack could change which tier is
  dominated.

## 6. Future work

1. **Eval set v3 (issue #3).** More distinct items and harder slices, 8–12 unit
   tests per code task including edge cases, multi-step reasoning items, and a
   long-context slice at a larger operating point to exercise the KV-swap
   regime. This directly addresses the small-n and leniency limitations above.
2. **Deployable verification.** Split each code task's tests into visible tests
   used by the verifier and hidden tests used for scoring, or generate tests
   with a model; then re-run the cascade. Probe vector and ultra through
   `/v1/chat/completions` for code to separate prompting failure from model
   capability.
3. **Cleaner cost claims.** Re-collect the oracle on the same day as an
   on-policy run with a hashed engine binary, control page-cache state (cold
   and warm), record CPU/RAM/disk/OS/power plan, and charge tier-switch costs
   to *all* moving policies (learned and oracle as well as the cascade).
4. **Evaluation rigor.** Group-aware splitting and a near-duplicate audit;
   repeated/grouped splits and RouterBench-style reporting with confidence
   intervals; strict-vs-lenient semantic matching ablations; `repair_code`
   ablations per tier.
5. **External API judge.** Run the implemented `--judge-kind api` backend on
   `harness/oracle_v2.jsonl` with a configured grader, report agreement and
   kappa against the primary metric, and use the disagreements to tighten the
   semantic matcher.
6. **Speculative-decoding extension.** The natural next project: use the cheap
   tier as a token-level drafter and the larger tier as verifier on the same
   fixed-VRAM hardware, measuring acceptance length and wall-clock savings
   under a hard memory budget. This bridges query-level routing and the
   speculative-decoding literature, and would test whether residency costs can
   be amortised across tokens rather than paid per query.

## 7. Reproducibility

See `README.md` and `DATA.md`. One command per tier for collection
(`harness/run_cycle2.ps1`), then `scoring/score.py`,
`analysis/report.py`/`report_cascade.py`, `analysis/review_baselines.py` for
the missing baselines and bootstrap CIs, and `analysis/verify_results.py` to
check the committed snapshots against the raw
data. Unit checks run without a GPU (`python tests/test_mjolnir.py`) and in CI;
mock pipelines exercise scoring, routing, cascades and judging end to end and
are explicitly excluded from results.

## References

- Chen, L., Zaharia, M., & Zou, J. (2023/2024). *FrugalGPT: How to Use Large
  Language Models While Reducing Cost and Improving Performance*.
  arXiv:2305.05176; TMLR 2024.
- Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E.,
  Kadous, M. W., & Stoica, I. (2024/2025). *RouteLLM: Learning to Route LLMs
  with Preference Data*. arXiv:2406.18665; ICLR 2025.
- Ding, D., Mallick, A., Wang, C., Sim, R., Mukherjee, S., Rühle, V.,
  Lakshmanan, L. V. S., & Awadallah, A. H. (2024). *Hybrid LLM: Cost-Efficient
  and Quality-Aware Query Routing*. arXiv:2404.14618; ICLR 2024.
- Yue, M., Zhao, J., Zhang, M., Du, L., & Yao, Z. (2023). *Large Language Model
  Cascades with Mixture of Thoughts Representations for Cost-efficient
  Reasoning*. arXiv:2310.03094.
- Madaan, A. et al. (2023). *AutoMix: Automatically Mixing Language Models*.
  arXiv:2310.12963.
- Hu, Q. J. et al. (2024). *RouterBench: A Benchmark for Multi-LLM Routing
  System*. arXiv:2403.12031.
- Alizadeh, K. et al. (2023/2024). *LLM in a Flash: Efficient Large Language
  Model Inference with Limited Memory*. ACL 2024.
- Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., &
  Dean, J. (2017). *Outrageously Large Neural Networks: The Sparsely-Gated
  Mixture-of-Experts Layer*. ICLR 2017.
- Fedus, W., Zoph, B., & Shazeer, N. (2022). *Switch Transformers: Scaling to
  Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR 2022.
- Leviathan, Y., Kalman, M., & Matias, Y. (2023). *Fast Inference from
  Transformers via Speculative Decoding*. ICML 2023.
- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., & Jumper, J.
  (2023). *Accelerating Large Language Model Decoding with Speculative
  Sampling*. ICML 2023.
