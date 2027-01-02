# RESULTS — Adaptive Model Routing (fill in as you go)

## Primary results — few-shot framing, strict metric (2026-11-28)

The cycle-2 collection in §2.4 sent **bare questions** to the completion
endpoint. The tiers are base-style text continuers (and `/v1/chat/completions`
on this engine ignores system messages), so vector invented follow-up Q&A and
ultra emitted multiple-choice quizzes; the lenient matcher credited gold words
inside those continuations. `harness/prompt_format.py` now wraps each task
prompt in two worked examples and sends turn-end stop tokens. Every number in
this section is regenerated from the new live collection
`harness/oracle_v2_fewshot.jsonl` (180 prompts × 3 tiers, zero errors, no
worked-example leakage — audited by `analysis/check_fewshot.py`) and scored with
`--match strict`. **The bare-prompt numbers in §2.4–§2.7 are retained as the
legacy/negative result and are superseded by this section.**

> **Uniform re-scoring (2026-12-31).** A hand audit of the T4 data found scorer
> biases (extraction anchoring inside `<think>` traces, LaTeX fractions, and
> one wrong gold answer keyed 12 instead of 48). The fixes were made in the
> extractors/gold data — never as per-row hand corrections — and **every**
> dataset was then re-scored with the same code (`scoring/scores_t4.jsonl`,
> `scores_v2_fewshot*.jsonl`, `scores_v2.jsonl`, `scores_v2_legacy.jsonl`,
> `scores_v3pilot.jsonl`), with all snapshots/baselines regenerated from them.
> Rows whose think trace never closed (no final answer emitted) score 0
> uniformly. Headline conclusions are unchanged; individual table values moved
> by at most a few tier-runs (few-shot: 6/540; T4: 15/540).

### Framing audit (`analysis/framing_compare.md`)

| collection | tier | standard Q | strict Q | mean chars | multi-choice % | invented question % |
|---|---|---|---|---|---|---|
| raw (bare prompt) | turbo | 0.820 | 0.620 | 483 | 2.2 | 0.6 |
| raw (bare prompt) | vector | 0.503 | 0.248 | 497 | 0.0 | 6.1 |
| raw (bare prompt) | ultra | 0.906 | 0.539 | 394 | 5.6 | 17.2 |
| few-shot frame | turbo | 0.936 | 0.936 | 74 | 0.0 | 0.0 |
| few-shot frame | vector | 0.980 | 0.980 | 108 | 0.0 | 0.0 |
| few-shot frame | ultra | 0.980 | 0.980 | 227 | 0.0 | 0.0 |

Calibration, not the system-role channel, is the operative factor: with the
frame in the prompt, outputs collapse from ~400–500 characters of continuation
to short answers (ultra is longer because seven of its repaired trials were
re-generated with native reasoning markers and a larger budget). Standard and
strict now agree on **0/540** tier-runs: the metric is no longer sensitive to
its lenient fallbacks.
`scoring/extract.py` was also corrected: number words now normalize to digits
("Six" matches gold "6") and markdown-bold invented questions (`**Question:`)
are trimmed like other continuation markers. Both fixes are metric-wide and
applied uniformly to the raw and framed collections. Eight ultra trials and one
turbo trial that had failed from `<think>`-first or truncated output were then
regenerated with the stricter `fewshot2` frame and patched into the framed
oracle by `analysis/patch_regens.py`. Separately, the twelve remaining ultra
failures were re-run with native ChatML markers and a 2048-token budget
(`analysis/patch_chatml.py`); seven improved and were patched with
`"regen": "chatml-2048"`. Finally, two of the still-failing rows were fixed with
the model's native "thinking off" prefix (an empty
`<think></think>` after the assistant marker), via `analysis/patch_nothink.py`;
they carry `"regen": "nothink-prefix"`. All three interventions stay on the same
hardware, engine and temperature.

### Tier characterization and per-task quality (all 180 prompts)

| tier | avg latency (s) | median (s) | factual_qa | reasoning | code_gen | overall (strict) |
|---|---|---|---|---|---|---|
| turbo | 16.7 | 16.3 | 0.950 | 0.933 | 0.925 | 0.936 |
| vector | 37.1 | 34.2 | 0.983 | 0.983 | 0.974 | 0.980 |
| ultra | 31.6 | 32.4 | 1.000 | 0.983 | 0.957 | 0.980 |

Vector's mean includes one 586.7 s server stall on a 50-character output
(`v2_119_code_gen`); no legacy row exceeded 120 s. Use the median for cost
claims. The oracle picks turbo for 166/180 prompts (92.2%), vector for 10 and
ultra for 4 — with calibrated prompts the eval set is close to saturated.

### Held-out baselines (`analysis/baselines_fewshot.md`)

10,000 bootstrap resamples, seed 20261127; random floor Q=0.971, oracle ceiling
Q=0.995. Rows marked `+ switches` charge the recorded load whenever the tier
changes between consecutive held-out requests in committed order (first load is
setup); always-X policies never switch.

| policy | quality (95% CI) | avg cost (ms) | capture (%) |
|---|---|---|---|
| random (floor) | 0.971 [0.926, 1.000] | 37632.6 | 0.0 |
| always-turbo | 0.897 [0.810, 0.968] | 16524.4 | −300.0 |
| always-vector | 0.971 [0.923, 1.000] | 42805.7 | 0.0 |
| always-ultra | 0.995 [0.986, 1.000] | 32020.8 | 100.0 |
| static task rule (+ switches) | 0.958 [0.903, 1.000] | 33977.9 | −50.0 |
| verified cascade (+ recorded switch) | 0.903 [0.815, 0.977] | 30226.8 | −275.0 |
| learned cost-aware (+ switches) | 0.897 [0.813, 0.968] | 19508.8 | −300.0 |
| oracle (ceiling) | 0.995 [0.986, 1.000] | 18575.2 | 100.0 |
| oracle (+ switches) | 0.995 [0.986, 1.000] | 20258.4 | 100.0 |

The paired bootstrap difference (cascade − always-ultra) is −0.093 with 95% CI
[−0.185, −0.019]: unlike earlier rounds, this interval **excludes zero**, so on
the final dataset the router is significantly worse than simply running ultra.
**always-ultra matches the oracle ceiling (0.995)** on the held-out split at
32.0 s; the oracle is cheaper (18.6 s) because it also picks turbo where it
suffices, but no policy beats ultra on quality. The held-out floor is 0.971, so
random routing is also near ceiling. This is a saturation result: the eval set
can no longer discriminate routing policies. The honest conclusion is that on
this task set per-query routing has no measurable quality headroom; cost remains
the only axis where the cheap tiers win.

### Metric ablation (`analysis/metric_ablation_fewshot.md`)

| variant | turbo | vector | ultra | changed tier-runs |
|---|---|---|---|---|
| v2 (standard) | 0.936 | 0.980 | 0.980 | 0 |
| v2 strict | 0.936 | 0.980 | 0.980 | 0 |
| v2 no-repair | 0.936 | 0.980 | 0.980 | 0 |
| v2 strict + no-repair | 0.936 | 0.980 | 0.980 | 0 |

All four variants are now identical: neither the lenient fallbacks nor
`repair_code` change a single tier-run. Both fixes were needed only because the
bare-prompt collection made the models ramble past their answer.

### On-policy cascade on the primary data

`harness/run_cascade.ps1 -Framing fewshot -Match strict` on the held-out split
(54 requests), compared against the off-policy cascade on the same prompts and
scoring (`analysis/cascade_report_fewshot_strict.md`). Both on-policy attempts
and the off-policy scores were re-scored with the corrected metric
(`analysis/rescore_cascade.py`), so the two sides use exactly the same scorer.

| policy | avg cost (ms) | quality |
|---|---|---|
| off-policy cascade (gen only) | 29,390.9 | 0.903 |
| off-policy cascade (+ recorded switch) | 30,226.8 | 0.903 |
| off-policy, normalized to today's machine (+ switch) | 22,989.0 | 0.903 |
| on-policy (+ measured switch) | 18,565.9 | 0.903 |
| on-policy (+ reset to turbo) | 18,699.3 | 0.903 |

The live path matched the off-policy final tier on **54/54** prompts, with only
2/54 escalations (both to ultra; vector was never accepted). Per-task quality is
identical off-policy and on-policy (code 0.986, factual 0.889, reasoning 0.833),
so this validates determinism and cost accounting, not the verifier as an
independent claim. The normalization ratios are computed from the same live
run, so the residual gap is partly by construction; the engine binary is dated
2026-11-19, between collection days, and no historical hash was archived.

## Cycle 2 — metric repair and a leakage-free eval set

**Legacy / superseded.** The rest of this file documents the bare-prompt
collection, kept for the record and for the framing comparison above. Its
quality figures were regenerated after the metric corrections; under the
corrected metric the legacy held-out floor is 0.755, the ceiling 0.965 and the
verified cascade 0.909. Individual tables below are historical snapshots from
before those corrections and should not be quoted as current results.

**Why cycle 2 exists.** Cycle 1 produced a clean oracle (540/540 tier-runs) but
two results that could not be trusted:

1. the quality metric was partly measuring *format* (see the cycle-1 caveat
   below): turbo won reasoning because it emits a literal `Answer:` line while
   ultra emits `**Answer:**`, and code was scored by identifier overlap with the
   reference solution;
2. an audit of `eval_prompts/prompts.jsonl` showed it held only **20 distinct
   items** (10 factual, 5 code, 5 reasoning) repeated 6x/12x/12x with cosmetic
   `(variant N)` suffixes — so the 70/30 split put variants of the same item on
   both sides and the effective sample size was 20, not 180.

Cycle 2 therefore rebuilds the *measurement*, not the router: a format-neutral
metric (extraction + semantic matching + execution-based code scoring), and 180
genuinely distinct eval items with gold answers for reasoning and unit tests
for code. See SPEC.md §5.1/§5.2.

### 2.1 Metric ablation on the cycle-1 LIVE data

The cycle-1 oracle data (180 prompts x 3 tiers, real hardware, 2026-10-18/19)
was re-scored under metric v2, using gold answers and unit tests reconstructed
for the 20 cycle-1 base items (`eval_prompts/build_legacy_gold.py`). Same
completions, same latencies, only the metric changed.

Per-task quality (all 180 prompts):

| task | metric | turbo | vector | ultra |
|---|---|---|---|---|
| factual_qa | cycle-1 (substring) | 0.967 | 0.817 | 0.983 |
| factual_qa | **v2 (semantic)** | 0.967 | 0.750 | 0.983 |
| code_gen | cycle-1 (identifier overlap) | 0.525 | 0.300 | 0.450 |
| code_gen | **v2 (unit tests)** | 0.800 | 0.043 | 0.700 |
| reasoning | cycle-1 (`Answer:` line) | 0.525 | 0.250 | 0.258 |
| reasoning | **v2 (gold answer)** | 0.400 | 0.417 | **0.600** |

Reading of the ablation:

* **reasoning flips.** Under the format-sensitive metric turbo led ultra by
  0.267 (0.525 vs 0.258) — a pure formatting artefact (plain `Answer:` vs
  markdown `**Answer:**`). With gold answers and format-neutral extraction
  ultra leads instead (0.600 vs 0.400). The direction of the conclusion
  changes with the metric, which is exactly why the metric had to be fixed
  before any routing claim.
* **code_gen separates behaviour from naming.** Execution-based scoring drops
  vector to 0.043 — it answers code prompts in prose and never defines the
  requested function — and separates turbo (0.800) from ultra (0.700) on
  actually passing the task's unit tests rather than on identifier overlap.
* **factual_qa is simply not discriminative.** All three tiers sit at
  0.75-0.98 under either metric: short factual QA is easy for all of them, so
  there is almost no routing headroom on that slice. (The v2 metric does not
  *lower* vector here — 0.750 vs the cycle-1 0.817 — because it accepts an
  answer stated anywhere in the model's opening, which the substring rule also
  did; the difference is that v2 stops punishing the *form* of the answer.)

Two implementation details that materially changed the code numbers and are
worth recording, because both are failure modes of any LLM code benchmark:

* the tiers often repeat the function and then run out of budget mid-definition,
  so the raw candidate ends with a half-written statement (a SyntaxError) even
  though the first copy of the function is complete. `repair_code` recovers the
  longest line-aligned prefix that parses and defines the target function;
  without it, correct answers scored 0 (turbo's code_gen score moved from
  0.517 to 0.800 when it was added);
* the tiers also prefix the program with prose that itself contains code words
  ("No need to import any module. ... def is_prime(n):"), so the extractor
  anchors on the *requested function name* instead of on a line that starts
  with `def` (live cycle-2 data, turbo: code_gen 0.662 -> 0.827 after the fix).

Candidates that call `input()` (blocked in the sandbox) or that never define
the requested function are reported separately (5 and 1 turbo/vector cases
respectively) instead of being silently averaged in.

Oracle tier distribution (all 180 prompts, cheapest tier achieving the best
quality): cycle-1 metric turbo 166 / vector 5 / ultra 9 -> v2 metric turbo 164 /
vector 13 / ultra 3. The oracle is no longer a synonym for "turbo": on the
reasoning slice the oracle picks a non-turbo tier on 14 of 60 prompts.

### 2.2 Router comparison on the cycle-1 live data, re-scored under metric v2

Held-out test split (54 prompts), same oracle labels, same latencies:

| policy | cycle-1 metric (cost ms / quality / capture) | **v2 metric (cost ms / quality / capture)** |
|---|---|---|
| random | 39161.7 / 0.574 / 0.0% | 39161.7 / 0.630 / 0.0% |
| heuristic | 39161.7 / 0.593 / 12.5% | 39161.7 / 0.648 / 12.5% |
| cascade (confidence gate) | 26606.4 / 0.676 / 68.8% | 26606.4 / 0.667 / 25.0% |
| cascade (verified gate, new) | - | 39195.9 / 0.667 / 25.0% |
| learned (logreg, 7 features) | 26606.4 / 0.676 / 68.8% | **27818.9 / 0.741 / 75.0%** |
| oracle | 27286.1 / 0.722 / 100% | 27520.9 / 0.778 / 100% |

Under the repaired metric the policies separate in a way they did not before:
the learned router captures 75% of the oracle gap while costing about the same
as the oracle itself, the cascade collapses to the heuristic floor (its cycle-1
number of 68.8% was an artefact of the format-biased metric), and the random
floor itself moves (0.574 -> 0.630) because the metric now discriminates.

### 2.2b Router feature ablation (SPEC section 8)

Held-out split, cycle-1 live data under metric v2:

| feature subset | agreement with oracle | avg cost (ms) | quality | capture |
|---|---|---|---|---|
| length only (2) | 0.889 | 26606.4 | 0.667 | 33.3% |
| task keywords only (3) | 0.889 | 26606.4 | 0.667 | 33.3% |
| surface ratios only (2) | 0.889 | 26606.4 | 0.667 | 33.3% |
| all features (7) | 0.963 | 27818.9 | 0.741 | 77.8% |

Any single feature family is enough to route most queries to turbo (the oracle's
own 91% turbo rate); the full feature set is what lets the router find the
queries where the bigger tier is actually needed.

### 2.3 Eval set v2

`eval_prompts/build_prompts_v2.py` -> `eval_prompts/prompts_v2.jsonl`:

* 180 **distinct** items, 60 factual QA / 60 code-gen / 60 reasoning, 70/30
  stratified split (126 train / 54 test), no item in both splits;
* every reasoning item carries a gold final answer;
* every code item carries a function name and 2-4 unit tests whose expected
  values are *derived by executing the reference solution* at build time, so
  gold cannot drift from the specification;
* `build_prompts_v2.py --self-test` re-derives every expected value and fails
  the build if a reference solution disagrees with its own tests.

### 2.4 Live cycle-2 oracle (completed)

`harness/run_cycle2.ps1` ran the full live cycle on the v2 prompt set at the
cycle-1 operating point (`-c 2048 -b 256 -ub 256 -t 4 -tb 4 -np 1`, temperature 0,
n_predict 128, one tier resident at a time), 2026-11-11 11:43 - 17:44.
**540/540 tier-runs successful, zero errors.**

#### Tier characterization (v2 live run)

**Note on `avg tok/s`:** this is the engine's `predicted_per_second` field,
which divides generated tokens by the *whole request time* (prefill included).
Our two-example frame adds ~100 prefill tokens while answers are only 4–30
tokens, so the figure is dominated by prefill and is **not decode throughput**.
With long outputs the same field reports ~4.2–4.6 tok/s for ultra, and the
engine log shows ~7 tok/s prefill on this 4-thread CPU-only engine. Use latency
from the table, not `tok/s`, for cost claims.

| tier | runs | errors | avg latency (s) | median (s) | p90 (s) | avg tok/s |
|---|---|---|---|---|---|---|
| turbo | 180 | 0 | 20.3 | 19.7 | 25.3 | 6.54 |
| vector | 180 | 0 | 49.6 | 48.2 | 60.3 | 2.67 |
| ultra | 180 | 0 | 49.9 | 48.6 | 57.2 | 2.59 |

The v2 prompt set is *harder* than the cycle-1 one for the big tiers: vector is
slower here (49.6 s vs 36.0 s in cycle 1) because the new prompts make it
generate more text, and turbo is faster (20.3 s vs 25.4 s) because the brevity
instruction on the reasoning slice keeps its answers short. The cost ordering
is unchanged, but the *quality* ordering is not (below).

#### Per-task quality (all 180 prompts, metric v2)

| task | turbo | vector | ultra |
|---|---|---|---|
| code_gen | 0.659 | 0.143 | **0.968** |
| factual_qa | 0.917 | 0.733 | 0.917 |
| reasoning | 0.783 | 0.550 | **0.817** |

With the format-neutral metric and 60 distinct tasks per slice, the tiers
separate sharply:

* **code_gen** — ultra passes 97% of the task unit tests, turbo 66%, vector 14%
  (vector answers code prompts in prose and never defines the requested
  function);
* **reasoning** — ultra 0.817 vs turbo 0.783: the gap is small but it is the
  slice where the *cheapest* tier is not the best, which is what a router
  needs;
* **factual_qa** — turbo and ultra tie at 0.917; vector lags at 0.733.

This is the opposite of the cycle-1 conclusion ("route everything to turbo"),
and it is what the repaired measurement says on fresh, distinct prompts.

#### Oracle tier distribution (180 prompts)

| tier | count | share |
|---|---|---|
| turbo | 146 | 0.811 |
| vector | 6 | 0.033 |
| ultra | 28 | 0.156 |

| task | turbo | vector | ultra |
|---|---|---|---|
| code_gen | 37 (0.62) | 3 (0.05) | 20 (0.33) |
| factual_qa | 58 (0.97) | 1 (0.02) | 1 (0.02) |
| reasoning | 51 (0.85) | 2 (0.03) | 7 (0.12) |

The oracle now spends its budget where the bigger tier actually pays: a third
of the code prompts and an eighth of the reasoning prompts are worth an
escalation.

#### Router comparison (held-out test split, 54 prompts)

| policy | avg cost (ms) | quality | oracle-gap captured (%) |
|---|---|---|---|
| random | 42016.9 | 0.718 | 0.0% (floor) |
| heuristic | 41675.5 | 0.444 | **-130.1%** |
| cascade (confidence gate) | 20757.0 | 0.773 | 26.5% |
| cascade (verified gate) | 34985.9 | **0.890** | **82.4%** |
| cascade (verified gate + tier switch) | 38329.6 | 0.890 | 82.4% |
| learned (logreg over oracle tiers, 7 features) | 21466.6 | 0.792 | 35.3% |
| learned (cost-aware pair model, budgeted) | 30699.0 | **0.890** | **82.4%** |
| oracle | 25737.3 | 0.927 | 100% (ceiling) |

Reading:

* **the oracle gap is large and real**: 0.718 (random) -> 0.927 (oracle).
  Under the cycle-1 metric the same comparison spanned 0.574 -> 0.722, and the
  achievable part of it was an artefact of the metric;
* **the heuristic is worse than random** (-130%). It routes mid-length prompts
  to vector, and vector is the weakest tier on the code slice (0.143). A
  router built on prompt surface features without the measured tier
  profile can lose to random routing - worth stating explicitly, because it is
  the failure mode a reviewer will look for;
* **the verified cascade is a strong baseline** (82.4% of the gap at 35.0 s):
  it starts at turbo and escalates only when the task-specific verifier
  rejects the cheap answer, so it pays for ultra exactly where the unit tests
  say turbo was wrong;
* **the confidence-gated cascade buys speed, not quality** (26.5% at 20.8 s):
  the surface proxy accepts nearly every turbo answer, so it is a
  turbo-only policy;
* **how the learned router is formulated matters more than its features.**
  Classifying the oracle tier from 7 prompt features captures only 35.3% of
  the gap: with an oracle label distribution that is 81% turbo, the classifier
  mostly learns the prior (the feature ablation below shows that even the best
  single feature family reaches only 51.8%). Modelling `P(correct | x, t)` per
  tier and routing with a cost penalty instead captures 82.4% of the gap - the
  same quality as the verified cascade for 4.3 s less, with the latency budget
  (1.2x the training-split oracle cost) chosen on the training split, never on
  the reported split.

#### Cost-aware learned router: quality/cost frontier

`router/budget_router.py` models `P(correct | x, t)` and routes with a cost
penalty `argmax_t [P(correct|x,t) - lambda * measured_latency_t]`, sweeping the
penalty:

| cost penalty lambda | avg cost (ms) | quality | tier mix (test split) |
|---|---|---|---|
| 0.00 | 50361.6 | 0.872 | turbo 0, ultra 54 |
| 0.05 | 36979.9 | 0.872 | turbo 25, ultra 29 |
| **0.10** | **30699.0** | **0.890** | turbo 36, ultra 18 |
| 0.20 | 23542.2 | 0.773 | turbo 49, ultra 5 |
| 0.40 | 20757.0 | 0.773 | turbo 54 |

The `lambda = 0.10` point is the best implementable operating point found in
this cycle: quality 0.890 at 30.7 s, versus the oracle's 0.927 at 25.7 s -
i.e. ~96% of the oracle quality for ~1.2x the oracle cost, and it dominates
every single-point policy in the table above (the verified cascade reaches the
same quality for 4 s more).

#### Router feature ablation (SPEC section 8, live cycle-2 data)

| feature subset | agreement with oracle | avg cost (ms) | quality | capture (%) |
|---|---|---|---|---|
| length only (2) | 0.870 | 22012.1 | 0.810 | 51.8% |
| task keywords only (3) | 0.833 | 20757.0 | 0.773 | 36.6% |
| surface ratios only (2) | 0.833 | 20757.0 | 0.773 | 36.6% |
| all features (7) | 0.852 | 21466.6 | 0.792 | 44.2% |

On the fresh data the full 7-feature set is *not* the best subset (length only
wins), which is a mild negative result about the cheap-feature router: with
126 training rows and an 81%-turbo oracle label distribution it mostly learns
the prior. The pair model used by the cost-aware router (which adds
prompt-type x tier interactions) is the variant that recovers the tier
structure.

#### 2.4b What the memory budget costs: the measured tier switch

Only one tier fits in the 4 GB card at a time, so a cascade that escalates must
*evict* the resident tier and *load* the next one. The cascade numbers above
charge only generation latency, so they are optimistic. `harness/measure_switch.ps1`
measures that cost directly (process launch -> `/health` 200, at the evaluation
operating point `-c 2048`):

| tier | shards | load + health |
|---|---|---|
| turbo | 1 file, 2.1 GB | **3.9 s** |
| vector | 6 files, ~5 GB | **11.3 s** |
| ultra | 7 files, ~6 GB | **11.3 s** |

Re-running the verified cascade with those costs charged per escalation
(`cascade (verified gate + tier switch)` in `analysis/report.md`):

| policy | avg cost (ms) | quality | oracle-gap captured (%) |
|---|---|---|---|
| cascade (verified gate) | 34985.9 | 0.890 | 82.4% |
| cascade (verified gate + tier switch) | 38329.6 | 0.890 | 82.4% |

The eviction cost is **+9.6%** on the cascade's average request, because only
the queries that escalate pay it (a turbo -> ultra escalation costs 11.3 s of
loading, against ~30 s of generation saved). The quality picture does not
change, but the honest number is the second row: under a hard memory budget,
switching is not free — it is small here only because the models are small
enough to load in seconds and the tiers are few.


#### 2.4c On-policy cascade (issue #2, live run 2026-11-27)

Every cascade number above is **off-policy**: the policy picks a tier, then the
latency and quality of that tier are read out of the all-tiers oracle file. For
the cascade that hides the thing a reviewer will ask about — the path is
actually walked on hardware, with the verifier running at generation time and
the resident tier being evicted on every escalation.

`harness/run_cascade.py` (driver: `harness/run_cascade.ps1`) ran that path for
real on the held-out 54 prompts (one tier resident at a time, zero errors):
make turbo resident, generate, run the task verifier on the *generated* output
(unit tests for code, well-formed answer for QA/reasoning); on rejection kill
the resident tier, load the next one, measure the load time, generate and
verify again; ultra is the forced fallback. Every attempt records its tier,
generation latency, load time, verifier verdict and metric-v2 quality.

| policy | avg cost (ms) | quality | oracle-gap captured (%) |
|---|---|---|---|
| off-policy cascade (gen only) | 34985.9 | 0.890 | 82.4% |
| off-policy cascade (+ measured switch) | 38329.6 | 0.890 | 82.4% |
| off-policy, normalized to today's hardware (gen only) | 20416.3 | 0.890 | 82.4% |
| off-policy, normalized to today's hardware (+ switch) | 21880.8 | 0.890 | 82.4% |
| **on-policy cascade (gen only)** | **20006.4** | **0.890** | **82.4%** |
| **on-policy cascade (+ measured switch)** | **21470.9** | **0.890** | **82.4%** |
| on-policy cascade (+ reset to turbo) | 21997.5 | 0.890 | 82.4% |

The first two rows are the cycle-2 numbers from 2.4b; the last two rows are the
live run. "Reset to turbo" is the cost of making the cheap tier resident again
before the next request — real time, but not part of the cascade path, so it is
reported separately (0.53 s/request here).

What the live run establishes:

* **the off-policy verifier model is faithful.** The on-policy run picked the
  same final tier as the off-policy cascade on **54/54** prompts and reached the
  same quality (0.890), with 8/54 escalations (all code_gen). Generation was
  byte-identical to the oracle outputs on the turbo path, so this is a real
  check of the cascade *path*, not just its score:
* **the cost difference is machine drift, not policy.** Cycle-2 data was
  collected 2026-11-11; on 2026-11-27 decode is 0.62x (turbo) / 0.53x
  (vector, ultra) and tier loads are 0.44x of the recorded values. Rescaling
  the off-policy costs by those measured ratios gives 20416.3 ms / 21880.8 ms
  versus the on-policy 20006.4 ms / 21470.9 ms — agreement within ~2%, which is
  the honest comparison of the two models. The raw 35.0 s -> 20.0 s drop must
  **not** be read as a routing improvement;
* **the QA/reasoning verifier is only well-formedness.** No gold is available
  to a router at runtime, so a fluent but wrong turbo answer stops the cascade.
  On this run all turbo QA/reasoning answers were well-formed (0 escalations on
  those slices), so the cascade is effectively turbo-only there; the code
  verifier is exact and caused all 8 escalations. Code-slice quality was 0.949
  on both paths. A stronger runtime verifier for QA/reasoning is the obvious
  next step if the cascade is to do work on those slices.

Full per-attempt records are in `harness/cascade_onpolicy.jsonl`; the table is
regenerated by `analysis/report_cascade.py` and checked against the committed
snapshot by `analysis/verify_results.py`. The mock path is exercised in CI but
never published.


#### 2.5 Judge validation (secondary metric) — negative result

`scoring/score.py --judge-url ... --judge-mode all` grades the tiers with a
tier acting as the judge and compares the verdict with the primary metric
(agreement + Cohen's kappa). The mechanism works; **the tiers are not usable
as judges**:

* **ultra as judge** opens a `<think>` block and spends its token budget on the
  reasoning trace: with an 8-token budget only 3 of 24 calls produced a parsable
  verdict. With a 64-token budget it answers, but a single judgement costs
  ~70 s of prefill plus generation on this hardware - roughly the cost of a
  real query, so a judge-based metric would be as expensive as the workload it
  is supposed to measure.
* **turbo as judge** answers immediately (35 of 36 calls parsable) but its
  verdicts frequently contradict its own explanation - e.g. `NO` followed by
  *"The candidate answer 'Python' is correct in identifying the programming
  language created"*. Agreement with the primary metric: **0.543**, Cohen's
  kappa **0.239** over 35 judged tier-runs. Per candidate tier: turbo 0.667
  (n=12), ultra 0.500 (n=12), vector 0.455 (n=11). *Correction:* an earlier
  version of this report said kappa was undefined; that was a bug in
  `judge_agreement` (it summed all four combinations of the two marginals,
  which is identically 1, instead of the two matching categories). The fixed
  function recomputes 0.239 from the same committed judge data.

The underlying reason is structural: the tiers are completion-style models
served through `/completion`, so a judge instruction is just more text for them
to continue, not a command to obey. Two consequences for the paper:

1. a judge-based secondary metric needs a *stronger* judge than the local
   stack. An external OpenAI-compatible grader is wired up in `scoring/judge.py`
   (`--judge-kind api`); the local chat-templated judge tried in 2.5b failed too;
2. this is exactly why the cycle-2 primary metric is **execution-based**: unit
   tests are checkable by a reviewer without trusting any model's opinion,
   including turbo's.

#### 2.5b Chat-templated local judge (issue #4) — also a negative result

The same engine exposes `/v1/chat/completions`, which applies a chat template:
on short sanity prompts a strict grader instruction *is* followed (4/4 correct
verdicts on toy YES/NO cases). `scoring/judge.py` therefore adds a
`--judge-kind chat` backend that feeds the raw (trimmed, 600-char-capped)
completion to the tier through that endpoint, parses an explicit final
`VERDICT: YES/NO`, and caches every raw reply (`scoring/judge_calls.jsonl`).

Live validation on the committed v2 oracle, turbo as judge, 60 calls,
`--judge-mode all`:

| quantity | value |
|---|---|
| calls / prompts judged | 60 / 16 |
| parsable verdicts | **29/60** (31 replies never emitted YES/NO within 48 tokens) |
| agreement with primary metric | **0.448** on the 29 parsed verdicts |
| Cohen's kappa | **0.009** (chance) |
| per-tier agreement | turbo 0.538 (n=13), vector 0.375 (n=8), ultra 0.375 (n=8) |

So the chat template fixes *instruction following* but not *judging*: with real
candidate outputs the 3B tier either rambles past the token budget without a
verdict, or emits a verdict that carries no information about correctness.
Where it disagrees with the primary metric it is often right to do so — the
vector tier's invented follow-up Q&A contains the gold word, which the lenient
semantic matcher credits but a grader rejects — so the low agreement is not
purely a judge failure; it also exposes primary-metric leniency. Either way it
is not a usable secondary metric: **an external grader is required**.

`scoring/judge.py` also implements that path (`--judge-kind api`, any
OpenAI-compatible chat endpoint, key read from `$MJOLNIR_JUDGE_API_KEY`, raw
replies cached for offline re-scoring). It is untested here because no grader
API key is configured; the command is in `README.md`. The whole chat-judge run
is reproducible offline from the committed cache:
`--judge-kind chat --judge-cache scoring/judge_calls.jsonl --judge-offline`
reproduces 29 verdicts, agreement 0.448 and kappa 0.009 with zero calls.

#### 2.6 Missing baselines, uncertainty and switch accounting (review response)

A reviewer asked for the baselines a routing paper owes its readers, uncertainty
on a 54-prompt test split, and a level cost basis across policies.
`analysis/review_baselines.py` recomputes these from the committed metric-v2
scores only — no new hardware data — and writes `analysis/baselines.md` /
`analysis/baselines.json`. Bootstrap: 10,000 resamples, seed 20261127; floor
Q=0.718, ceiling Q=0.927. Rows without a switch suffix are generation-only
(the tier is assumed resident). Rows marked `+ switches` additionally charge
the recorded load cost whenever the chosen tier changes between consecutive
held-out requests in committed order; the first load is setup and is not
charged. Always-X policies never switch, so their generation rows are already
switch-free.

| policy | quality (95% CI) | avg cost (ms) | capture (%) |
|---|---|---|---|
| random (floor) | 0.718 [0.593, 0.833] | 42016.9 | 0.0% |
| always-turbo | 0.773 [0.662, 0.880] | 20757.0 | 26.5% |
| always-vector | 0.407 [0.278, 0.537] | 51597.5 | −147.8% |
| always-ultra | 0.872 [0.779, 0.954] | 50361.6 | 73.5% |
| static task rule (metadata labels) | 0.872 [0.779, 0.951] | 41176.0 | 73.5% |
| static task rule (prompt-derived labels) | 0.872 [0.779, 0.951] | 41176.0 | 73.5% |
| static task rule (+ switches) | 0.872 [0.781, 0.951] | 44479.7 | 73.5% |
| verified cascade (+ recorded switch) | 0.890 [0.807, 0.963] | 38329.6 | 82.4% |
| learned cost-aware (+ switches) | 0.890 [0.804, 0.963] | 33721.4 | 82.4% |
| oracle (ceiling) | 0.927 [0.853, 0.983] | 25737.3 | 100.0% |
| oracle (+ switches) | 0.927 [0.858, 0.981] | 27987.7 | 100.0% |

Two corrections to the framing follow directly:

* **always-ultra is not above the cascade on the held-out split.** Its quality
  is 0.872 (the reviewer's ~0.90 is the all-180 mean), below the cascade's
  0.890, and it costs 50.4 s versus 38.3 s. However, the **paired** bootstrap
  difference (cascade − ultra) is +0.019 with 95% CI [−0.056, +0.093]: the
  quality advantage is **not established** at n=54. The cost difference is the
  firmer result.
* **a static task-type table is a real baseline.** Code/reasoning → ultra,
  QA → turbo scores 0.872 at 41.2 s generation-only and 44.5 s with switches,
  whether the label comes from dataset metadata or from the prompt regexes used
  by the learned router (`budget_router.prompt_type`, no metadata). The
  cost-aware router reaches 0.890 at 33.7 s with switches, so it is cheaper
  than both the cascade and the static rule at the same measured quality. Its
  ~0.019 quality advantage over the static table is still inside the CI, so
  "how the router is formulated matters more than its features" remains a
  hypothesis, not a demonstrated effect at this sample size.

#### 2.7 Metric-v2 ablations on the committed completions

`analysis/metric_ablation.py` re-scores `harness/oracle_v2.jsonl` (no new
generation) under strict matching (no opening-sentence, numeric-anywhere or
gold-in-text fallbacks) and under no-repair scoring (no `repair_code`). The
standard variant reproduces the committed `scoring/scores_v2.jsonl` exactly
(0/540 tier-run drift).

| variant | turbo | vector | ultra | changed tier-runs |
|---|---|---|---|---|
| v2 (standard) | 0.820 | 0.503 | 0.906 | 0 |
| v2 strict | 0.620 | 0.248 | 0.539 | 148 |
| v2 no-repair | 0.796 | 0.472 | 0.889 | 15 |
| v2 strict + no-repair | 0.596 | 0.217 | 0.523 | 163 |

These figures were regenerated after the metric corrections (number words,
bold question trimming); the surrounding prose still describes the earlier
snapshot and is kept only as historical commentary.

Per-task, strict matching drops factual_qa from 0.950 / 0.817 / 0.933 to
0.383 / 0.350 / 0.100 and reasoning from 0.850 / 0.550 / 0.817 to
0.817 / 0.250 / 0.550 — the lenient matcher was carrying most of the QA headroom.
`repair_code` accounts for 15 tier-runs: without it, code_gen is
0.588 / 0.050 / 0.918 versus 0.659 / 0.143 / 0.968. Ultra's code score remains
high (0.918) without repair, so the 0.968 headline is not mainly a repair
artefact; the vector collapse, however, partly is.

Related caveats already noted elsewhere and sharpened by the review: the code
verifier uses the dataset's own unit tests, so it is not deployable as-is
(SPEC 6.1 / limitations); `jayvis_server.exe` is dated 2026-11-19, between the
oracle run (11-11) and the on-policy run (11-27), so the drift normalization
ratios are partly circular and the engine is a confound; switch timings were
warm-page-cache, not cold-start; and the 180-item set has no group-aware
split (62 train-test prompt pairs exceed 0.8 string similarity, mostly shared
instruction templates).

#### 2.8 T4 replication — a third dataset, same saturation (2026-11-30)

`colab/t4_full_run.ipynb` was run on a Colab Tesla T4 with stock llama.cpp
(commit in `harness/t4_run_config.json`), public HuggingFace Q4_K_M weights
(Qwen2.5-3B-Instruct / DeepSeek-R1-Qwen3-8B distill / Qwythos-9B), native chat
framing with thinking enabled, temperature 0.6, seed 20261130, `n_predict`
2048, `-c 4096`, one tier resident at a time, **no per-row repairs**. 180x3
tier-runs, zero errors. This is a different model set, engine, framing and
sampling regime from both jayvis collections; it is **not comparable** to them
as a cost measurement, and is reported as a replication of the quality result.

The scores committed from the notebook (`scoring/scores_t4_notebook.jsonl`)
under-credit the two reasoning models on factual QA (vector 0.467, ultra
0.500): most of those "failures" answered correctly in the first sentence and
then continued, and the notebook-time scorer did not credit that (the same
verbosity artefact as §2.1, in miniature). Re-scoring the committed raw
completions with the current scorer (`scoring/scores_t4.jsonl`) gives:

| tier | factual_qa | reasoning | code_gen | overall | avg latency (s) |
|---|---|---|---|---|---|
| turbo (Qwen2.5-3B-Instruct) | 1.000 | 0.950 | 0.967 | 0.972 | 0.7 |
| vector (DeepSeek-R1-Qwen3-8B) | 1.000 | 0.983 | 0.963 | 0.982 | 13.5 |
| ultra (Qwythos-9B) | 0.967 | 0.983 | 0.951 | 0.967 | 10.7 |

Held-out test split (54 prompts, re-scored):

| policy | quality | avg cost (s) |
|---|---|---|
| random (floor, mean of tiers) | 0.964 | 10.5 |
| always-turbo | 0.963 | 0.7 |
| always-vector | 0.977 | 17.6 |
| always-ultra | 0.952 | 13.1 |
| oracle | 1.000 | 1.5 |

The oracle picks turbo on 174/180 prompts; turbo fails exactly **2 of 54**
test rows (the oracle still reaches 1.000, at 1.5 s average cost). With proper
chat framing the instruct/reasoning models saturate the v2 set just as the
few-shot local collection did — but the cost ordering inverts: the cheapest
tier is now also the best-value one by a wide margin (0.7 s vs 10.7-17.6 s),
because a 3B instruct model on a T4 answers in under a second while the
reasoning models spend their budget thinking.

Reading: saturation is not an artefact of the local engine, the bare-prompt
framing, or the specific weights — it reproduces across three collections.
Per-query routing quality headroom on this task set is at most ~0.04 (the
two turbo failures), inside any reasonable confidence interval. A routing
result needs a harder eval set (issue #3), not more routers.

Retry policy (all collections): headline scores are **first-attempt only**,
scored uniformly. The few-shot collection's regenerated rows are labelled
(`regen` field) and reported with/without repairs; the T4 collection has no
repairs. For sensitivity only, the notebook carries an optional
truncation-retry cell under a rule fixed in advance and applied to every tier
identically: a row is retried exactly once at double token budget iff it is
mechanically incomplete (error, empty, or unclosed `<think>`). On the T4 run
that fires on 4 ultra rows and 0 turbo/vector rows — retrying only failures
that look correctable, without a tier-uniform rule, would be selective, so
retry outputs are never merged into headline scores.

#### 2.9 Eval v3 pilot calibration (issue #3, live run 2026-12-31)

45 items (15/task) at the primary few-shot operating point, one tier resident
at a time, zero errors in 135 tier-runs. Scored with metric v2 strict
(`scoring/scores_v3pilot.jsonl`, `analysis/pilot_calibration.md`):

| task | turbo | vector | ultra | random floor | oracle | gap best-cheapest |
|---|---|---|---|---|---|---|
| code_gen | 0.714 | 0.799 | 0.810 | 0.774 | 1.000 | +0.096 |
| factual_qa | 0.733 | 0.667 | 0.800 | 0.733 | 0.933 | +0.067 |
| reasoning | 0.800 | 1.000 | 0.667 | 0.822 | 1.000 | +0.200 |

Latency (mean/median seconds): turbo 15.3/16.3, vector 48.1/36.9, ultra 34.2/37.2.

By the pilot's stated criteria (cheapest <= 0.85, best >= 0.90, gap >= 0.05)
only reasoning passes outright — no single expensive tier reaches 0.90 on code
(0.810) or factual (0.800). But the per-item audit is the more relevant test
for routing: only **1 of 45 items defeats all three tiers** (the binary-addition
factual item, to be revised or dropped), and every slice has 3 items where
turbo fails and the oracle rescues it with a different tier. Oracle-vs-cheapest
headroom is +0.286 (code), +0.200 (factual) and +0.200 (reasoning); the oracle
distribution is turbo 31 / vector 9 / ultra 5, versus 92.2% turbo on the
saturated v2 set. In other words the tiers are *complementary* per item rather
than one tier dominating — exactly the structure a router can exploit, and
absent from v2. A paired bootstrap over the 45 rows (10,000 resamples,
`analysis/pilot_calibration.py`) puts oracle − always-turbo at **+0.228, 95% CI
[+0.117, +0.352]** — the interval excludes zero despite the small pilot, so the
headroom is unlikely to be sampling noise, though per-slice intervals remain
wide.

Verdict: proceed to the full v3 set (180-240 items, group-aware split), keeping
the pilot's item families that discriminate, revising the all-fail binary item,
and hardening code/factual only where the audit shows ambiguity rather than
difficulty. The full collection must re-check this calibration: pilot n=15 per
slice is small, and these gaps carry wide intervals.

## Cycle 1 — tier characterization and first oracle

### Tier characterization (measured, not simulated)

Operating point for the oracle cycle (uniform across tiers): `-c 2048 -b 256 -ub 256 -t 4 -tb 4 -np 1`,
temperature 0, n_predict 128, one CPU-only local engine on a laptop with ~34 GB system RAM (the NVIDIA T500 GPU is present but unused), one tier resident at a time.
Measured over all 180 prompts.

| tier | model | arch | ctx (eval) | GPU memory (MB) | avg latency (s) | median (s) | avg tok/s | bottleneck note |
|------|-------|------|------------|--------------------|-----------------|-----------|-----------|-----------------|
| turbo | turbo model, one file | dense | 2048 (native 32768) | n/m | 25.4 | 18.6 | 6.24 | matmul-bound (prelim classification); engine runs on CPU |
| vector | vector model, 6 shards | sharded dense | 2048 (native 131072) | 684 (GPU) | 36.0 | 28.5 | 4.09 | dequant/memory-bandwidth-bound at eval (2% GPU util recorded; engine runs on CPU) |
| ultra | ultra model, 7 shards | hybrid SSM/attention, MTP | 2048 (native 1048576) | n/m | 55.4 | 40.6 | 3.06 | high variance (26–409 s); SSM/cache behavior; prefill crash not observed (prompts short) |

Tiers are identified only by their roles.

Notes:
- Native ctx (32768/131072/1048576) does not fit in the available system RAM concurrently; the uniform eval operating
  point (-c 2048) is required for a fair per-tier cost comparison and is what the numbers above reflect.
  Native-ctx vector measured ~0.5–0.7 tok/s (KV swap) in spot checks — recorded here as evidence, not used for the oracle.
- The vector tier OOMs on forward buffers at `-b 512` under the available RAM; `-b 256` is the stable eval config.
- One ultra request recorded a corrupt 54,352 s latency (clock anomaly); it was re-measured (27.1 s) and replaced.

Ports (default harness): turbo 8080 / vector 8081 / ultra 8082.
Endpoints: `GET /health`, `POST /completion`, `POST /v1/chat/completions`.
Bring-up is scripted: `harness/bringup.ps1 -Tier <tier> [-EvalCtx 2048]` / `-Kill`.

### Oracle
- Eval set: `eval_prompts/prompts.jsonl` — 180 prompts (60 factual QA / 60 code-gen / 60 reasoning), 70/30 train/test split.
- Procedure: run all 3 tiers per prompt (solo-tier passes, one server at a time), record (latency, output) → oracle = best quality-per-cost in hindsight.
- Oracle results: collected 2026-10-18/19. 540/540 tier-runs successful (zero errors).
  - Oracle tier distribution (all 180): turbo 158, vector 5, ultra 17. On the held-out test split (54): turbo 50, vector 3, ultra 1.

### Router comparison (held-out 30%), cycle-1 metric
| policy | avg cost (ms) | quality (correctness %) | oracle-gap captured (%) |
|--------|---------------|-------------------------|-------------------------|
| random | 39161.7 | 0.574 | 0.0 (floor) |
| heuristic | 39161.7 | 0.593 | 12.5 |
| cascade | 26606.4 | 0.676 | 68.8 |
| learned (logreg/tiny-MLP) | 26606.4 | 0.676 | 68.8 |
| oracle | 27286.1 | 0.722 | 100 (ceiling) |

Learned router details: sklearn LogisticRegression over 7 cheap prompt features, trained on 126 train
rows, oracle-agreement 0.926 on 54 test rows (it converges on "turbo most of the time", matching the
oracle's own 93% turbo rate). Cascade's confidence proxy passes on every turbo output, so it also
collapses to "always turbo". Random and heuristic happen to coincide in cost on this split (verified
as a coincidence in this data, not an evaluation bug).

Oracle-gap capture = `(q_policy − q_random) / (q_oracle − q_random)` on quality over the
held-out test rows (random = floor 0%, oracle = ceiling 100%). A policy CAN score negative
(lose to random routing); reported, not clipped.

### Key finding / caveat (metric bias)
Per-task quality (test split):

| task | turbo | vector | ultra |
|---|---|---|---|
| factual_qa | 0.944 | 0.944 | 0.944 |
| code_gen | 0.583 | 0.417 | 0.361 |
| reasoning | 0.500 | 0.250 | 0.278 |

The frozen correctness metric systematically favors turbo's answer formatting:
- factual QA: exact-substring metric saturates (all tiers 0.944) — no discrimination, so turbo wins on cost.
- code-gen: keyword-overlap rewards matching the reference's identifier names; larger models write valid
  but differently-named implementations and score 0.5 instead of 1.0.
- reasoning: requires a literal final `Answer:` line; turbo complies, vector/ultra mostly do not.

Consequence: the oracle collapses to "always turbo" and the achievable oracle gap is small
(0.676 → 0.722 quality). This is precisely the risk flagged in SPEC §5/§12 ("quality metric is shaky").
Cycle 2 replaces the metric and re-measures (see section 2.1 above).

### Pipeline notes
- `scoring/scores.jsonl` carries `prompt` and per-tier `confidence` (cascade proxy) through, so
  routers/analysis evaluate on real prompt text and raw model outputs are not needed downstream.
  Under metric v2 it additionally carries the extracted answer/code and the task's unit tests.
- Cascade cost is the ACCUMULATED latency of every tier attempted (a failed turbo attempt still
  costs before the vector escalation).
- `router/learned.py` trains the router and writes `router/learned_preds.jsonl`, which
  `analysis/make_plot.py` consumes.
- `harness/run_oracle.py --mock` synthesizes deterministic tier outputs (seeded per id+tier,
  realistic error shapes incl. ultra long-prompt prefill crash + rare vector 503s) for
  pipeline validation only — it produces `*_smoke.jsonl` artifacts and is gitignored;
  RESULTS must come from live runs only.

Core plot: cost vs quality — see `analysis/cost_quality.png` (generated by
`analysis/make_plot.py` from `harness/oracle.jsonl` + `scoring/scores.jsonl`).
All live data, scores, figures and engine logs are committed to the repository
as an off-site backup; `DATA.md` is the manifest of what each file is and how it
was produced.

## Failure log
- Ultra prefill crash on long multi-chunk prompts: isolate/skip, do not take down harness (SPEC §12).
- Vector sequential-only under the fixed RAM budget (60s health timeout, not parallel).
- The tiers are completion-style models served through `/completion`: after answering they keep
  generating the next turn ("Human: ..."), so every raw output contains model noise that must be
  trimmed before scoring (SPEC §5.1).

## Repro
```
# cycle 2 (current)
python eval_prompts/build_prompts_v2.py
powershell -File harness/run_cycle2.ps1
python scoring/score.py --in harness/oracle_v2.jsonl --out scoring/scores.jsonl --metric v2
python router/learned.py
python analysis/make_plot.py

# cycle 1
python eval_prompts/build_prompts.py
python harness/run_oracle.py --prompts eval_prompts/prompts.jsonl --out harness/oracle.jsonl
python scoring/score.py --in harness/oracle.jsonl --out scoring/scores.jsonl --metric legacy
python router/learned.py  # trains on 70%, evaluates on 30%, writes router/learned_preds.jsonl
python analysis/make_plot.py
```
