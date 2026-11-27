# The Metric Decides: Measurement Lessons from Cost-Aware Routing Across Heterogeneous Local Model Tiers under a Fixed VRAM Budget

Working paper (workshop submission; arXiv preprint). This file is the narrative;
all numbers come from the committed measurements in `RESULTS.md` and are
checked by `analysis/verify_results.py`. A LaTeX version is in `paper.tex`.
Version: 2026-11-27.

## Abstract

Given a fixed, small memory budget and locally-hosted models with very different
cost/quality/architecture profiles (dense transformer vs hybrid SSM), learn a
routing policy `r(x) -> tier` per query and measure how close it gets to the
oracle Pareto frontier — using real hardware numbers.

This paper's main finding is about the *measurement*, not the router. In a first
cycle on a single NVIDIA T500 laptop GPU (4 GB VRAM) hosting three tiers — a
dense 3B transformer, a sharded 8B dense model and a sharded 9B hybrid
SSM/attention model — a format-sensitive quality metric made the oracle collapse
onto the cheapest tier, and an eval set with only 20 distinct items leaked across
the train/test split. Both produced a clean, publishable-looking conclusion:
"route everything to the cheapest tier". Rebuilding the metric around
format-neutral extraction and executable unit tests, and replacing the eval set
with 180 distinct items, reverses that conclusion: on the held-out 54 prompts,
random routing scores 0.718 and the oracle 0.927, and the cheapest tier is no
longer best on code or reasoning.

Against that repaired measurement, a cascade gated on a task-specific verifier
captures **82.4% of the oracle gap** at quality 0.890, and a cost-aware learned
router reaches the same quality for 4.3 s less. These are modest effects: the
paired bootstrap difference between the cascade and always-ultra is +0.019 with
95% CI [−0.056, +0.093], while a static task-type table reaches 0.872 at lower
cost than always-ultra. An on-policy run with real tier eviction reproduces the
off-policy tier path on 54/54 prompts under greedy decoding — validating the
cost accounting, not the verifier as an independent claim — and shows that the
recorded latency drift between collection days is largely a machine-state
confound. A judge-based secondary metric was explored and found unreliable at
this scale (chat judge: 29/60 parsable verdicts, kappa 0.009). We contribute an
auditable measurement pipeline, the negative results that changed what the paper
can claim, and a routing instantiation whose headline effect is smaller than the
measurement lessons.

## 1. Introduction

Most efficient-inference work assumes a serving cluster with reversible cost,
though not all of it — Hybrid LLM, for example, explicitly considers an
edge-versus-cloud split. Our deployment is the stricter case: the memory budget
`B` is fixed and small, the models are already on disk, and only a subset can be
resident. The question is therefore *orchestration*: which heterogeneous local
model should answer this query when paying for a bigger model also means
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
VRAM ceiling. LLM in a flash (Alizadeh et al., 2023/2024) streams weights under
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
-np 1`, temperature 0, `n_predict` 128, one tier resident at a time.

| tier | model | architecture | native ctx | avg latency (s, v2) | avg tok/s (v2) |
|---|---|---|---|---|---|
| turbo | qwen2 3B, single file | dense 36L, matmul-bound | 32,768 | 20.3 | 6.54 |
| vector | qwen3 8B, 6 shards | dense + YaRN 4x, dequant/IO-bound | 131,072 | 49.6 | 2.67 |
| ultra | qwen35 9B, 7 shards | hybrid SSM128 + full-attn/4 + MTP1, YaRN 4x | 1,048,576 | 49.9 | 2.59 |

The tiers differ simultaneously in size, family, training, quantization and
context length, so "we vary architecture" is a description of the testbed, not a
controlled variable.

### 3.2 Formalization

Tiers `M = {m_1..m_k}` have measured cost `c_i` (end-to-end latency, folding in
generation and tier switching) and per-query quality `q_i(x)`. Budget `B` is a
hard VRAM ceiling permitting only a subset of tiers to be resident, so a tier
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

1. trim the model's own conversation continuation (`Human: ...`) — tiers are
   completion-style models that keep talking after answering;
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
quality (all 180): code_gen 0.659 / 0.143 / **0.968**; reasoning 0.783 / 0.550 /
**0.817**; factual_qa 0.917 / 0.733 / 0.917. The oracle picks turbo on 146/180
(81.1%), ultra on 28 (15.6%), vector on 6 (3.3%).

### 4.2 The eval set manufactured the first result

The cycle-1 set had 10 distinct factual questions, 5 code tasks and 5 reasoning
questions repeated 6×/12×/12× with cosmetic suffixes; the 70/30 split placed
variants of the same item on both sides, so the effective sample size was 20.
The "route everything to turbo" conclusion was therefore both a metric artefact
and a leakage artefact. Cycle 2 replaced the measurement, not the router.

### 4.3 Metric tuning remains a limitation

`repair_code` moved turbo's cycle-1 code score from 0.517 to 0.800; function-name
anchoring moved it from 0.662 to 0.827 on live v2 data. These are post-hoc fixes
made after inspecting outputs. We can now quantify them by re-scoring the
committed completions (`analysis/metric_ablation.py`): strict matching drops
factual_qa from 0.917 / 0.733 / 0.917 to 0.383 / 0.300 / 0.133, so the lenient
matcher was carrying most QA headroom; no-repair scoring changes 15 tier-runs
and drops code_gen to 0.588 / 0.050 / 0.918 from 0.659 / 0.143 / 0.968. Ultra's
code score stays high (0.918) without repair, so 0.968 is not mainly a repair
artefact; the vector collapse partly is. The metric is defensible but remains
post-hoc tuned and not fully audited.

## 5. Routing results as an instantiation

### 5.1 Policy comparison (held-out 54 prompts)

| policy | avg cost (ms) | quality | capture |
|---|---|---|---|
| random | 42,016.9 | 0.718 | 0.0% (floor) |
| heuristic | 41,675.5 | 0.444 | −130.1% |
| cascade (confidence gate) | 20,757.0 | 0.773 | 26.5% |
| cascade (verified gate) | 34,985.9 | **0.890** | **82.4%** |
| cascade (verified + tier switch) | 38,329.6 | 0.890 | 82.4% |
| learned (oracle-tier classifier) | 21,466.6 | 0.792 | 35.3% |
| learned (cost-aware, budgeted, λ=0.1) | 30,699.0 | **0.890** | **82.4%** |
| oracle | 25,737.3 | 0.927 | 100% (ceiling) |

The heuristic loses to random because it routes mid-length prompts to vector,
the weakest tier on code. The classifier mostly learns the 81%-turbo prior. The
cost-aware pair model's frontier traces 50.4k/0.872 → 37.0k/0.872 → 30.7k/0.890 →
23.5k/0.773 → 20.8k/0.773 (ms/quality); the selected point reaches ~96% of
oracle quality for ~1.2× oracle cost.

### 5.2 Missing baselines, uncertainty and switch accounting

`analysis/review_baselines.py` recomputes from committed scores; 10,000 bootstrap
resamples, seed 20261127. Floor Q=0.718, ceiling Q=0.927. Rows without a switch
suffix are generation-only (tier assumed resident); rows marked `+ switches`
charge the recorded load cost whenever the chosen tier changes between
consecutive held-out requests in committed order, with the first load treated as
setup. Always-X policies never switch, so their generation rows are already
switch-free.

| policy | quality (95% CI) | avg cost (ms) | capture |
|---|---|---|---|
| always-turbo | 0.773 [0.662, 0.880] | 20,757.0 | 26.5% |
| always-vector | 0.407 [0.278, 0.537] | 51,597.5 | −147.8% |
| always-ultra | 0.872 [0.779, 0.954] | 50,361.6 | 73.5% |
| static task rule (metadata or prompt-derived) | 0.872 [0.779, 0.951] | 41,176.0 | 73.5% |
| static task rule (+ switches) | 0.872 [0.781, 0.951] | 44,479.7 | 73.5% |
| verified cascade (+ recorded switch) | 0.890 [0.807, 0.963] | 38,329.6 | 82.4% |
| learned cost-aware (+ switches) | 0.890 [0.804, 0.963] | 33,721.4 | 82.4% |
| oracle | 0.927 [0.853, 0.983] | 25,737.3 | 100.0% |
| oracle (+ switches) | 0.927 [0.858, 0.981] | 27,987.7 | 100.0% |

Always-ultra scores 0.872 **on the test split** (the all-180 mean is higher),
below the cascade, but the paired bootstrap difference is +0.019 with 95% CI
[−0.056, +0.093]: the quality advantage is not established at n=54; the cost
difference (38.3 s vs 50.4 s) is firmer. A static task-type table — code/
reasoning → ultra, QA → turbo — reaches the same 0.872 at 41.2 s generation-only
and 44.5 s with switches, and needs no dataset metadata because
`budget_router.prompt_type` infers type from prompt regexes. With switches
charged to all moving policies, the cost-aware router reaches 0.890 at 33.7 s,
cheaper than both the cascade and the static rule at the same measured quality;
its ~0.019 quality advantage over the static table is still inside the CI.

### 5.3 Memory budget and on-policy validation

Only one tier fits; escalation evicts and loads the next tier: 3.9 s (turbo),
11.3 s (vector), 11.3 s (ultra). Charging this per escalation moves the verified
cascade from 34,985.9 to 38,329.6 ms at unchanged quality (+9.6%).

| policy | avg cost (ms) | quality |
|---|---|---|
| off-policy cascade (+ recorded switch) | 38,329.6 | 0.890 |
| off-policy, normalized to today's hardware (+ switch) | 21,880.8 | 0.890 |
| on-policy (+ measured switch) | 21,470.9 | 0.890 |
| on-policy (+ reset to turbo) | 21,997.5 | 0.890 |

The live path picked the same final tier as the off-policy cascade on 54/54
prompts with 8 escalations and byte-identical turbo generations. Under greedy
decoding and a deterministic verifier that is expected: it validates
determinism and live cost accounting, **not** the verifier as an independent
claim. The raw 35.0 s → 20.0 s drop is machine drift, not a routing gain: decoded
tokens were 0.62× (turbo) / 0.53× (vector, ultra) and loads 0.44× of the
recorded times. The normalization ratios come from the same live run, so the
~2% agreement is partly by construction; the current engine binary is dated
2026-11-19, between the two collection dates, and no historical hash was
archived, so an engine change cannot be ruled out.

Across the live run vector was attempted 8 times and accepted 0 times; final
tiers were turbo 46/54 and ultra 8/54, never vector. Because vector answers code
prompts in prose rather than defining the function — the same format failure
that invalidated metric v1 — and all tiers used completion-style `/completion`,
the defensible claim is "vector failed under this prompting", not that it is
intrinsically dominated. Vector and ultra through `/v1/chat/completions` for code
have not been tried.

## 6. Limitations

- **One hardware class.** A single NVIDIA T500 laptop GPU with 4 GB VRAM;
  latency, load times and the cost frontier are hardware-specific, and even one
  machine changed materially across weeks.
- **Small evaluation.** 180 distinct prompts, 54 held out; 2–4 unit tests per
  code item; wide bootstrap CIs; factual slice saturated; split not group-aware
  (62 train–test pairs >0.8 similarity).
- **Verifier not deployable.** Code acceptance uses the dataset's hidden unit
  tests — the same tests that score quality. QA/reasoning can only check answer
  well-formedness at runtime.
- **Judge reliability unresolved.** Both local judge paths failed (Appendix A);
  the external API path is implemented but untested; no independent validation
  of the primary metric exists.
- **Engine and cache confounds.** Binary mtime between runs, no archived hash,
  warm-page-cache switch timings, no CPU/RAM/disk/OS/power-plan record.
- **Architecture not isolated, metric tuned post-hoc, 128-token cap.** See
  Sections 3.1, 4.3; the ablation quantifies strict matching and repair.
- **Switch accounting is off-policy.** The `+ switches` rows charge recorded
  warm-cache loads when the tier changes between consecutive held-out requests
  in committed order; they do not model concurrency, page-cache misses or the
  reset to the cheap tier outside the cascade path.
- **Three tiers** is an instantiation, not a general solution.

## 7. Future work

1. **Eval set v3 (issue #3):** more distinct items and harder slices, 8–12 unit
   tests per code task including edge cases, multi-step reasoning, and a
   long-context slice to exercise the KV-swap regime.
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
   drafter and the larger tier as verifier on the same fixed-VRAM hardware,
   measuring acceptance length and savings; this amortises residency across
   tokens rather than paying per query.

## 8. Conclusion

The strongest contribution of this work is not a router but a measurement:
the metric and the eval set decided what the first experiment appeared to show.
After repairing both, routing headroom is real but modest — a verifier-gated
cascade captures 82.4% of the oracle gap at a lower cost than always-ultra,
though its quality advantage over that baseline is not significant at n=54.
An on-policy run with real tier switches confirms the cost accounting under
greedy decoding and exposes how much of the apparent speedup was machine drift.
Judge-based validation failed twice. We therefore argue for execution-based,
reviewer-checkable metrics and for publishing the negative measurements that
change what a paper can claim.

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
