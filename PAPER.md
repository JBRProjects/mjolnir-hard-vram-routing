# The Metric Decides: Measurement Lessons from Cost-Aware Routing Across Heterogeneous Local Classifier Tiers under a Hard RAM Budget

Working paper (workshop submission; arXiv preprint). This file is the narrative;
all numbers come from the committed measurements in `RESULTS.md` and are
checked by `analysis/verify_results.py`. A LaTeX version is in `paper.tex`.
Version: 2026-11-29.

## Abstract

Given a fixed, small memory budget and locally-hosted models with very
different cost/quality/architecture profiles, learn a
routing policy `r(x) -> tier` per query and measure how close it gets to the
oracle Pareto frontier — using real hardware numbers.

This paper's main finding is about the *measurement*, not the router. Across
three live collections on a CPU-only local engine with a fixed system-RAM
budget — three heterogeneous local models with different size,
architecture and latency profiles — each time we repaired the measurement, the
publishable-looking conclusion changed. Cycle 1 used a format-sensitive metric
and an eval set with only 20 distinct items leaked across the split; it said
"route everything to the cheapest tier". Cycle 2 rebuilt the metric around
format-neutral extraction and executable unit tests and used 180 distinct
items; on the *bare-prompt* collection that reversed the conclusion (random
floor 0.755, oracle 0.965, cascade 0.909). A third collection found a larger
confound still: the harness sent bare questions to completion-style tiers, so
vector invented follow-up Q&A and ultra emitted multiple-choice quizzes, and
the lenient matcher credited gold words inside those continuations. On this
engine `/v1/chat/completions` ignores system messages, so the instruction had
to be delivered in the prompt itself. Two worked examples per task plus
turn-end stop tokens cut outputs from ~400–500 to 74–227 characters and changed
strict quality from 0.620 / 0.248 / 0.539 to 0.936 / 0.980 / 0.980 for
turbo / vector / ultra. A fourth repair fixed two metric bugs — number words
("Six" for gold "6") and markdown-bold invented questions were not handled —
and eighteen distinct trials that failed from reasoning-prefix or truncated
output were patched after regeneration, the last two using the native
"thinking off" token prefix. Tier ranking depends on the answer format, but
with the repairs applied ultra and vector tie at the top in the final patched
dataset. On the held-out 54 prompts
the random floor is 0.971 against an oracle ceiling of 0.995, **always-ultra
matches the ceiling (0.995)** at 32.0 s, and the verified cascade captures
**−275%** of the oracle gap. This eval set is effectively saturated and
per-query routing has no quality headroom left to capture.

We therefore report the measurement decisions that changed what the paper can
claim: a metric that measured format, a leaked split, a prompt format that
measured continuation prior, a saturated held-out gap, judge-based secondary
metrics that failed (chat judge: 29/60 parsable verdicts, kappa 0.009), and
latency drift between collection days that is largely a machine-state
confound. We contribute an auditable, integrity-checked measurement pipeline
(`analysis/check_fewshot.py`, `framing_compare.py`) and a routing instantiation
whose headline effect is smaller than the measurement lessons.

## 1. Introduction

Most efficient-inference work assumes a serving cluster with reversible cost,
though not all of it — Hybrid LLM, for example, explicitly considers an
edge-versus-cloud split. Our deployment is the stricter case: the memory budget
`B` is fixed and small, the models are already on disk, and only a subset can be
resident. The question is therefore *orchestration*: which heterogeneous local
model should answer this query when paying for a bigger one also means
evicting the current one?

We built MJØLNIR, a per-query router over three tiers behind one HTTP interface,
and measured it against a hindsight oracle. The router turned out not to be the
hard part. The metric that defined "correct" rewarded output *format*, and the
eval set contained only 20 distinct items repeated under cosmetic suffixes. Fixing
those two problems changed the direction of the result. We therefore present the
paper as a measurement study with a routing instantiation, rather than as a new
router:

- a format-neutral, execution-based quality metric and a self-checking,
  leakage-free eval set (Section 3);
- the negative results that invalidated a first, apparently strong conclusion
  (Section 4);
- an auditable router comparison with missing baselines, bootstrap intervals,
  measured tier-switch cost and an on-policy validation (Section 5);
- an explicit account of what remains unresolved (Sections 6–7, Appendix A).

## 2. Related work

**LLM cascades.** FrugalGPT (Chen, Zaharia & Zou, 2023/2024) introduced learned
cheap-to-expensive chains over API models, reporting up to 98% cost reduction at
matched quality. Mixture-of-Thoughts cascades (Yue et al., 2023) escalate using
consistency across reasoning representations; AutoMix (Madaan et al., 2023) uses
self-verification and a POMDP escalation policy. Our cascade is similar in shape
but different in what it pays: local models, one resident at a time, with a
measured eviction+load cost (3.9 s / 11.3 s / 11.3 s), and a task-specific
executable verifier for code rather than a learned quality estimator.

**Model routing.** RouteLLM (Ong et al., 2024/2025) trains routers from human
preference data to choose between a strong and a weak model; Hybrid LLM (Ding et
al., 2024) learns quality-aware routing between local and cloud models;
RouterBench (Hu et al., 2024) provides oracle and cost–quality evaluation for
multi-LLM routers. These settings assume both models are available at call time.
In a hard-memory setting the router is also a residency decision, and a naive
prompt-feature router can be *worse than random* because it ignores the measured
tier profile.

**Mixture-of-experts and limited-memory serving.** Sparse MoE (Shazeer et al.,
2017) and Switch Transformers (Fedus et al., 2022) route computation *inside* a
model with identical experts; we route *whole models* per query under a fixed
memory ceiling. LLM in a flash (Alizadeh et al., 2023/2024) streams weights under
limited memory; we keep whole tiers on disk and make residency a routing choice.

**Speculative decoding.** Leviathan et al. (2023) and Chen et al. (2023) use a
small drafter and a large verifier at token granularity. Our work is query-level
routing; the two are natural complements (Section 7).

> Bibliographic details should be verified against final venues before submission.

## 3. Testbed and measurement protocol

### 3.1 Tiers

All tiers are served by one engine (`jayvis_server.exe`) through `GET /health`,
`POST /completion` and `POST /v1/chat/completions` on ports 8080/8081/8082. The
operating point is identical for every tier: `-c 2048 -b 256 -ub 256 -t 4 -tb 4
-np 1`, temperature 0, `n_predict` 256, one tier resident at a time. The engine
is CPU-only: the GPU flags are accepted as no-ops, so the fixed budget is system
RAM, not VRAM.

| tier | class | architecture | native ctx | avg latency (s) | median (s) | avg tok/s |
|---|---|---|---|---|---|---|
| turbo | turbo model, one file | dense, matmul-bound | 32,768 | 16.7 | 16.3 | 1.54 |
| vector | vector model, 6 shards | sharded dense, dequant/IO-bound | 131,072 | 37.1 | 34.2 | 1.00 |
| ultra | ultra model, 7 shards | hybrid SSM/attention, MTP | 1,048,576 | 31.6 | 32.4 | 1.13 |

`avg tok/s` is the engine's `predicted_per_second`, i.e. tokens divided by
*total request time including prefill*. With ~100 prefill tokens and 4–30-token
answers it is dominated by prefill (≈7 tok/s on this CPU-only, 4-thread engine),
not decode (~4 tok/s for ultra on long outputs). Use latency for cost claims.

Models are referred to only by their tier roles; the study compares tiers,
not model families.

Vector's mean includes one 586.7 s server stall on a 50-character output; the
median is the usable cost figure. Tokens/s are lower than in cycle 2 because
the framed answers are short and prefill now dominates the request.

The tiers differ simultaneously in size, family, training, quantization and
context length, so "we vary architecture" is a description of the testbed, not a
controlled variable.

### 3.2 Formalization

Tiers `M = {m_1..m_k}` have measured cost `c_i` (end-to-end latency, folding in
generation and tier switching) and per-query quality `q_i(x)`. Budget `B` is a
hard RAM ceiling permitting only a subset of tiers to be resident, so a tier
choice implies a residency cost. Router `r(x) -> i` is chosen before generation
and must be cheap relative to it. The objective is maximum quality at a latency
budget (or minimum cost at a quality floor). The oracle picks the cheapest tier
achieving maximum quality in hindsight; random routing is a sanity floor.
Oracle-gap capture is `(Q_policy − Q_random)/(Q_oracle − Q_random)`.

### 3.3 Harness

- **Offline oracle** (`harness/run_cycle2.ps1`, `run_oracle.py`): bring one tier
  up, run all 180 prompts, record raw completion, latency and engine timings,
  kill the tier, merge. 540/540 tier-runs, zero errors (2026-11-11).
- **Switch cost** (`measure_switch.ps1`): process launch to `/health` 200 at the
  operating point, recorded in `harness/switch_cost.json`. These are warm
  page-cache timings, not cold starts.
- **On-policy cascade** (`run_cascade.py`): make turbo resident, generate, verify
  the generated output; on rejection kill and load the next tier, measure the
  load, generate and verify again; ultra is the forced fallback. Per request it
  records every attempted tier, generation latency, measured load time, verifier
  verdict, metric-v2 quality, and the reset-to-turbo cost before the next request.
- **Verification of the record**: raw data and scores are committed (`DATA.md`);
  `analysis/report.py`, `report_cascade.py`, `review_baselines.py` and
  `verify_results.py` regenerate and check every published number. Mock pipelines
  are labelled and excluded from results.

### 3.4 Metric v2 and the eval set

Metric v1 required a literal `Answer:` line and scored code by identifier overlap
with the reference. Metric v2:

1. trim the model's own conversation continuation (`Human: ...`) — tiers
   are completion-style and keep talking after answering;
2. extract a final answer from any surface form and compare it to gold
   semantically (case, punctuation, articles, units, thousands separators,
   numeric equality, short containment);
3. for code, **execute** the candidate against unit tests in a sandbox,
   scoring the fraction passed; `repair_code` recovers the longest parseable
   function prefix from truncated repetitions, and extraction anchors on the
   requested function name when prose prefixes the code. Both fixes materially
   changed live scores and are not yet ablated per tier.

The eval set was rebuilt in the same cycle: 180 *distinct* items (60 factual QA,
60 code, 60 reasoning), 126 train / 54 test, no item in both splits; gold answers
for reasoning, function names and unit tests for code. Test expectations are
derived by executing the reference solution at build time, with a self-test that
fails the build if a reference disagrees with its tests. The v1 set had only 20
distinct items repeated with cosmetic `(variant N)` suffixes. The new split is
deterministic and stratified but **not group-aware**: 62 train–test prompt pairs
exceed 0.8 string similarity, mostly from shared instruction templates.

### 3.5 Polices evaluated

Random; heuristic (prompt length and keywords); confidence cascade (surface
proxy); verified cascade (unit tests for code, well-formed answer for
QA/reasoning, every attempted tier paid for); learned oracle-tier classifier
(logistic regression, seven prompt features); cost-aware learned router
(`argmax_t [P(correct|x,t) − λ·c_t]`, λ=0.1 chosen on train against a 1.2×
train-oracle budget); oracle.

## 4. Measurement findings (the main result)

### 4.1 The metric reversed the conclusion

Re-scoring the same cycle-1 completions under v2:

| task | metric | turbo | vector | ultra |
|---|---|---|---|---|
| factual_qa | cycle-1 | 0.967 | 0.817 | 0.983 |
| factual_qa | **v2** | 0.967 | 0.750 | 0.983 |
| code_gen | cycle-1 (identifier overlap) | 0.525 | 0.300 | 0.450 |
| code_gen | **v2 (unit tests)** | 0.800 | 0.043 | 0.700 |
| reasoning | cycle-1 (`Answer:` line) | 0.525 | 0.250 | 0.258 |
| reasoning | **v2 (gold answer)** | 0.400 | 0.417 | **0.600** |

Under v1, turbo led ultra on reasoning 0.525 vs 0.258 purely because of markdown
formatting; under v2, ultra leads 0.600 vs 0.400. On the fresh v2 set, per-task
quality (all 180): code_gen 0.659 / 0.143 / **0.968**; reasoning 0.850 / 0.550 /
**0.817**; factual_qa 0.950 / 0.817 / 0.933. The oracle picks turbo on 148/180
(82.2%), ultra on 26 (14.4%), vector on 6 (3.3%).

### 4.2 The eval set manufactured the first result

The cycle-1 set had 10 distinct factual questions, 5 code tasks and 5 reasoning
questions repeated 6×/12×/12× with cosmetic suffixes; the 70/30 split placed
variants of the same item on both sides, so the effective sample size was 20.
The "route everything to turbo" conclusion was therefore both a metric artefact
and a leakage artefact. Cycle 2 replaced the measurement, not the router.

### 4.3 Prompt framing is the larger confound

`repair_code` moved turbo's cycle-1 code score from 0.517 to 0.800, and
function-name anchoring moved it from 0.662 to 0.827 on bare-prompt v2 data —
post-hoc fixes made after inspecting outputs. The bare-prompt re-scoring
(`analysis/metric_ablation.py`) showed how much of that was noise: strict
matching dropped factual_qa from 0.917 / 0.733 / 0.917 to 0.383 / 0.300 / 0.133
and no-repair scoring changed 15 tier-runs. A third collection identified the
cause. The harness sent bare questions to completion-style tiers; vector then
invented follow-up Q&A, ultra emitted multiple-choice quizzes, and the lenient
matcher credited gold words inside those continuations. Because this engine's
chat endpoint ignores system messages, the fix delivers the instruction as two
worked examples in the prompt plus turn-end stop tokens
(`harness/prompt_format.py`).

| collection | turbo | vector | ultra | mean output chars |
|---|---|---|---|---|
| bare prompt, lenient | 0.798 | 0.503 | 0.906 | 483 / 497 / 394 |
| bare prompt, strict | 0.592 | 0.248 | 0.550 | — |
| framed, strict | 0.936 | 0.980 | 0.980 | 74 / 108 / 227 |

The full audit (`analysis/framing_compare.md`, `check_fewshot.json`) finds zero
multi-choice or invented-question continuations after framing, zero errors, and
no worked example present in the eval set. We also corrected two metric bugs
after auditing every wrong answer: `numeric_tokens` now maps number words to
digits ("Six" → 6) and `trim_continuation` cuts markdown-bold invented questions
(`**Question:`). On the framed data all four metric variants are identical —
neither the lenient fallbacks nor `repair_code` change a single tier-run.
**Definition of "patched".** Twenty-three distinct tier-runs were
regenerated across three rounds; eighteen improved and were written back into
the oracle, each with a `regen` label recording its protocol: nine `fewshot2`
(stricter short-answer instruction, 256-token cap), seven `chatml-2048` (native
chat markers, 2048-token cap), and two `nothink-prefix` (native thinking-off
token prefix, 1024-token cap). Seventeen of the eighteen are ultra runs and one
is a turbo run; no vector run was patched. **These rows were selected because
they failed, and they were generated under different protocols** — "patched"
does not mean one uniform protocol, and it does not mean the original frame with
only thinking disabled. Without these repairs ultra scores 0.902 and vector
0.975, so the reported 0.980 is a property of the final patched dataset.

## 5. Routing results as an instantiation

### 5.1 Policy comparison (held-out 54 prompts, framed strict)

| policy | avg cost (ms) | quality | capture |
|---|---|---|---|
| random | 37,632.6 | 0.971 | 0.0% (floor) |
| heuristic | 40,886.1 | 0.934 | −150.0% |
| cascade (confidence gate) | 26,981.9 | 0.934 | −150.0% |
| cascade (verified gate) | 29,390.9 | 0.903 | −275.0% |
| cascade (verified + tier switch) | 30,226.8 | 0.903 | −275.0% |
| learned (oracle-tier classifier) | 16,890.1 | 0.897 | −300.0% |
| learned (cost-aware, budgeted) | 18,106.9 | 0.897 | −300.0% |
| oracle | 18,575.2 | 0.995 | 100% (ceiling) |

The cheap tier is now accurate enough that *random* tier selection scores
0.971, against a ceiling of 0.995. The remaining gap is 0.024 quality points,
so routers that add latency without adding quality score below the floor. The
oracle picks turbo on 166/180 prompts; the task-type and cost-aware features
have almost nothing left to discriminate. This is the opposite of the
bare-prompt result and is the strongest instance of the paper's thesis: the
measurement setup decided the routing conclusion twice.

### 5.2 Missing baselines, uncertainty and switch accounting

`analysis/review_baselines.py` recomputes from the primary scores; 10,000
bootstrap resamples, seed 20261127. Floor Q=0.971, ceiling Q=0.995. Rows marked
`+ switches` charge the recorded load cost whenever the chosen tier changes
between consecutive held-out requests in committed order, with the first load
treated as setup. Always-X policies never switch.

| policy | quality (95% CI) | avg cost (ms) | capture |
|---|---|---|---|
| always-turbo | 0.897 [0.810, 0.968] | 16,524.4 | −300.0% |
| always-vector | 0.971 [0.923, 1.000] | 42,805.7 | 0.0% |
| always-ultra | 0.995 [0.986, 1.000] | 32,020.8 | 100.0% |
| static task rule (+ switches) | 0.958 [0.903, 1.000] | 33,977.9 | −50.0% |
| verified cascade (+ recorded switch) | 0.903 [0.815, 0.977] | 30,226.8 | −275.0% |
| learned cost-aware (+ switches) | 0.897 [0.813, 0.968] | 19,508.8 | −300.0% |
| oracle (ceiling) | 0.995 [0.986, 1.000] | 18,575.2 | 100.0% |
| oracle (+ switches) | 0.995 [0.986, 1.000] | 20,258.4 | 100.0% |

**always-ultra matches the oracle ceiling on the held-out split** (0.995) at
32.0 s. The paired bootstrap difference (cascade − always-ultra) is −0.093 with
95% CI [−0.185, −0.019]; unlike earlier rounds this interval excludes zero, so
the router is significantly worse than running ultra alone. Over all 180
prompts ultra and vector tie at 0.980. Because the floor is 0.971 and the ceiling
0.995, the capture statistic is negative for most policies — a saturation
property of this eval set, not a claim that routing is harmful. The cheap turbo
tier is the practical choice where cost dominates; the
router's potential gain is smaller than the measurement noise.

### 5.3 Memory budget and on-policy validation

Only one tier fits; escalation evicts and loads the next tier: 3.9 s (turbo),
11.3 s (vector), 11.3 s (ultra). On the primary collection, charging this per
escalation moves the off-policy verified cascade from 29,390.9 to 30,226.8 ms at
unchanged quality (+2.8%).

| policy | avg cost (ms) | quality |
|---|---|---|
| off-policy cascade (+ recorded switch) | 30,226.8 | 0.903 |
| off-policy, normalized to today's machine (+ switch) | 22,989.0 | 0.903 |
| on-policy (+ measured switch) | 18,565.9 | 0.903 |
| on-policy (+ reset to turbo) | 18,699.3 | 0.903 |

Both the on-policy attempts and the off-policy scores were re-scored with the
corrected metric (`analysis/rescore_cascade.py`), so the two sides use the same
scorer. The live path picked the same final tier as the off-policy cascade on
**54/54** prompts, with only 2/54 escalations (both code_gen; vector attempted
twice and rejected both times, then ultra). Per-task quality is identical
off-policy and on-policy (code 0.986, factual 0.889, reasoning 0.833). Under greedy decoding
and a deterministic verifier that is expected: this validates determinism and
live cost accounting, **not** the verifier as an independent claim. The
normalization ratios come from the same live run, so the agreement is partly by
construction; the engine binary is dated 2026-11-19, between collection days,
and no historical hash was archived.

Unlike the legacy bare-prompt run, vector's two rejections here are not evidence
of intrinsic weakness: on the framed data vector is strong (0.980 strict over
180 prompts, 0.974 on code) while ultra ties vector overall (0.980). They
reflect the cascade's gate
on two specific prompts. The legacy run — 8 vector attempts, 0 acceptances,
final tiers turbo 46/54 and ultra 8/54 — is archived in `RESULTS.md`.

### 5.4 Replication on a second hardware/model stack (T4)

To check that saturation is not an artefact of the local engine or the specific
weights, the same 180 prompts were re-collected on a Colab Tesla T4 with stock
llama.cpp, public instruct/reasoning weights (Qwen2.5-3B-Instruct /
DeepSeek-R1-Qwen3-8B / Qwythos-9B), native chat framing with thinking enabled,
temperature 0.6, fixed seed and no per-row repairs (`colab/t4_full_run.ipynb`,
RESULTS 2.8). This dataset is not cost-comparable to the local collections; it
tests the quality claim under a different protocol. Re-scored with the same
metric, the tiers reach 0.962–0.980 overall; on the held-out split random
routing scores 0.964, always-turbo 0.963 at 0.7 s (the 3B instruct model is
15–25× faster than the reasoning tiers on this GPU), and the oracle 1.000 at
1.4 s — turbo fails exactly 2 of 54 held-out rows, so the routing headroom over
the trivial always-cheapest policy is 0.037 quality points. Saturation therefore
reproduces across three collections (different models, engines, framings and
sampling), which is the robustness evidence for the paper's negative result:
on this task set there is no measurable per-query routing gain to capture, and
a harder eval set is a prerequisite for any future routing claim.

### 5.5 Preliminary harder-set pilot: headroom returns

To test whether that conclusion is a property of the task set rather than of
routing itself, we built a 45-item calibration pilot (issue #3; RESULTS 2.9):
harder factual items, two-plus-step reasoning, and code tasks with 6–8
edge-case unit tests, collected live at the primary few-shot operating point
(135/135 runs, zero errors). The cheap tier drops to 0.71–0.80 per slice (from
0.93–0.95 on v2), no single expensive tier dominates (vector is perfect on
reasoning at 1.000 but weakest on factual at 0.667; ultra leads code/factual
quality only marginally), and only 1 of 45 items defeats all tiers. The tiers
are *complementary per item*: the oracle distribution is turbo 31 / vector 9 /
ultra 5, against 92.2% turbo on v2. Paired bootstrap (10,000 resamples) puts
oracle − always-turbo at **+0.228 quality, 95% CI [+0.117, +0.352]** — the
interval excludes zero despite the small pilot, with per-slice headroom of
+0.286 (code), +0.200 (factual) and +0.200 (reasoning). This is preliminary
evidence only (n = 15 per slice, no train/test split, no router trained on it),
but it shows the saturation above is a property of the v2 task set: on items
where the cheap tier actually fails, per-query routing headroom reappears.
The full v3 collection (180–240 items, group-aware split) is future work; the
pilot's role here is to bound that claim, not to make it.

## 6. Limitations

- **One hardware class.** A CPU-only local engine on one laptop, with a fixed
  system-RAM budget (~34 GB total; the NVIDIA T500 GPU is present but unused —
  the engine accepts the GPU flags as no-ops). Latency, load times and the cost
  frontier are hardware-specific, and even one machine changed materially
  across weeks.
- **Small, now saturated evaluation.** 180 distinct prompts, 54 held out; 2–4
  unit tests per code item; wide bootstrap CIs; the framed floor (0.971) is
  close to the ceiling (0.995); split not group-aware (62 train–test pairs
  >0.8 similarity). Routing conclusions from this gap are fragile.
- **Framing sensitivity.** The measured quality depends strongly on the prompt
  frame: the same tiers score 0.620 / 0.248 / 0.539 bare and 0.931 / 0.975 /
  0.991 framed under strict matching, with the ranking depending on the answer
  budget. No claim is made about other prompt formats or engines.
- **Verifier not deployable.** Code acceptance uses the dataset's hidden unit
  tests — the same tests that score quality. QA/reasoning can only check answer
  well-formedness at runtime.
- **Judge reliability unresolved.** Both local judge paths failed (Appendix A);
  the external API path is implemented but untested; no independent validation
  of the primary metric exists.
- **Engine and cache confounds.** Binary mtime between runs, no archived hash,
  warm-page-cache switch timings, no CPU/RAM/disk/OS/power-plan record.
- **Architecture not isolated, metric tuned post-hoc, 256-token cap.** See
  Sections 3.1, 4.3; the ablation quantifies strict matching and repair on the
  framed data, where repair changes zero runs.
- **Switch accounting is off-policy.** The `+ switches` rows charge recorded
  warm-cache loads when the tier changes between consecutive held-out requests
  in committed order; they do not model concurrency, page-cache misses or the
  reset to the cheap tier outside the cascade path.
- **Three tiers** is an instantiation, not a general solution.

## 7. Future work

1. **Eval set v3 (issue #3):** the framed floor is 0.971 against a 0.995
   ceiling, so the current set cannot discriminate routers; use more distinct
   items, harder slices, 8–12 unit tests per code task including edge cases,
   multi-step reasoning, and a long-context slice.
2. **Deployable verification:** visible/hidden test splits or model-generated
   tests; probe vector and ultra through `/v1/chat/completions` for code.
3. **Cleaner cost claims:** same-day oracle and on-policy collection with a
   hashed engine binary, controlled cache state, full system telemetry, and
   switch costs charged to all moving policies.
4. **Evaluation rigor:** group-aware splitting, near-duplicate audit, repeated
  /grouped splits with CIs, and stricter answer/verifier designs that retain
  coverage without the lenient fallbacks quantified in Section 4.3.
5. **External API judge:** run the implemented `--judge-kind api` backend with a
   configured grader and report agreement/kappa against the primary metric.
6. **Speculative-decoding extension:** use the cheap tier as a token-level
   drafter and the larger tier as verifier on the same fixed-memory hardware,
   measuring acceptance length and savings; this amortises residency across
   tokens rather than paying per query.

## 8. Conclusion

The strongest contribution of this work is not a router but a sequence of
measurements: the metric, the eval split, the prompt format and the token budget
each decided what an experiment appeared to show. After repairing the metric,
split, prompt format, two metric bugs and the native reasoning switch, the
held-out gap is 0.024 quality points (0.971 floor, 0.995 ceiling), always-ultra
matches the ceiling on that split, and a verifier-gated cascade captures
**−275%** of the gap — on this saturated eval set there is essentially no
routing headroom left to claim.
An on-policy run with real tier switches confirms the cost accounting under
greedy decoding and exposes how much of the apparent speedup was machine drift.
Judge-based validation failed twice. We therefore argue for framing audits and
integrity-checked collections, execution-based reviewer-checkable metrics, and
for publishing the negative measurements that change what a paper can claim.

## Appendix A. Judge validation (negative results)

Through `/completion`, ultra opens a `<think>` block and spends an 8-token verdict
budget on reasoning (3/24 parsable); with 64 tokens a judgement costs ~70 s.
Turbo answers immediately (35/36 parsable) but its verdicts contradict their own
explanations; agreement 0.543. The report originally said kappa was undefined:
that was a bug in `judge_agreement`, which summed all four combinations of the
two marginals (identically 1) instead of the matching categories. The corrected
kappa is **0.239** over 35 judged tier-runs.

The chat endpoint applies a chat template and follows a strict grader instruction
on short sanity prompts (4/4). On the committed oracle (turbo, 60 calls, mode
`all`) only **29/60** replies were parsable within the token budget; on those,
agreement was 0.448 and kappa **0.009** (chance). Raw replies are cached, so the
run replays offline with zero calls. Some disagreements are informative: vector's
invented follow-up Q&A contains gold words that the lenient matcher credits and a
grader rejects. An external OpenAI-compatible grader backend is implemented but
untested (no API key), and no external agreement number is claimed.

## Appendix B. Reproducibility

`README.md` and `DATA.md` list the committed data. Collection:
`harness/run_cycle2.ps1`; scoring: `scoring/score.py`; reports:
`analysis/report.py`, `report_cascade.py`, `review_baselines.py`; verification:
`analysis/verify_results.py`. Unit checks (`python tests/test_mjolnir.py`) and
labelled mock pipelines run in CI without a GPU or API key.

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
