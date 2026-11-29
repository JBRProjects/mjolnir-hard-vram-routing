# Adaptive Model Routing Under Hard Memory Constraints

**Working title:** *Cost-Aware Routing Across Heterogeneous Local Model Tiers under a Hard RAM Budget*

## 1. One-line pitch

Given a fixed, small memory budget and a set of locally-hosted models with very different cost/quality/architecture profiles (dense transformer vs. hybrid SSM), learn or design a routing policy that decides, per query, which tier to run on — and measure how close that policy gets to the Pareto frontier an oracle could achieve, using real hardware numbers rather than simulated ones.

## 2. Why this is the strongest candidate

Almost all "efficient inference" literature assumes elastic compute: if quality suffers, spin up a bigger GPU. The realistic constraint for personal/edge deployment is the opposite — the memory budget is fixed and small, and the question is how to make the most of a *heterogeneous* stack of models that are already sitting on disk. This is exactly the situation your turbo/vector/ultra tiers create: three real models with measured, divergent cost profiles (turbo matmul-bound, vector dequant-bound, ultra a hybrid SSM/full-attention architecture with its own bottleneck shape), running on a single CPU-only engine under a fixed system-RAM budget. That's a testbed most academic groups have to fake. You already have it, instrumented, with real per-token timing data.

This also avoids the most common failure mode of this kind of project: routing papers that never touch real weights and just simulate a cost model. Yours would be argued from measured numbers on your own inference engine.

## 3. Research question

> Under a fixed memory budget, does a lightweight, learned per-query routing policy over heterogeneous model tiers achieve meaningfully better cost-quality tradeoffs than static or heuristic routing — and how much of the theoretical (oracle) gain does it actually capture?

Secondary question, if time allows: does routing accuracy degrade gracefully or catastrophically as memory pressure forces tier eviction (i.e., not all tiers resident at once)? *Cycle 2 measurement:* the eviction cost is now measured (`harness/measure_switch.ps1`: turbo 3.9 s, vector 11.3 s, ultra 11.3 s to make a tier resident at `-c 2048`). Charging it per escalation moves the verified cascade from 34985.9 ms to 38329.6 ms at unchanged quality (0.890, 82.4% of the oracle gap) - i.e. on this testbed eviction degrades routing *gracefully*, but the numbers must carry the term.

## 4. Formalization

- **Tiers:** a set of models `M = {m_1, ..., m_k}` with known/measured cost `c_i` (latency, memory footprint) and unknown-per-query quality `q_i(x)`.
- **Budget:** hard memory ceiling `B` (system RAM here), which may force some tiers to be swapped rather than resident — this is the part standard MoE/cascade literature usually ignores, and where your turbo/vector/ultra footprint differences already give you real numbers to work with.
- **Router:** a function `r(x) -> i` choosing a tier before generation begins (cheap, since it must not dominate the cost it's trying to save).
- **Objective:** minimize expected cost subject to a quality floor, or equivalently maximize quality subject to a latency/memory budget — report both framings, since reviewers will ask for the one you didn't pick.
- **Oracle upper bound:** for each query in your eval set, the best tier *in hindsight* (ran all tiers, picked the best quality-per-cost) — this is your ceiling, and the gap between your router and it is your main result.

## 5. What "quality" means here (the part to nail down first)

This is the single biggest risk to the project, so resolve it before writing any routing code:
- Cheapest defensible option: use a judge model (or your own ultra tier) to score turbo/vector outputs pairwise on a held-out prompt set, producing a relative quality ranking rather than an absolute score.
- Alternative: task-specific correctness where possible (code-execution pass/fail, factual QA with known answers) — stronger evidence, narrower scope.
- Recommendation: pick one small, task-specific correctness benchmark (e.g., a code-gen or factual-QA slice) as your primary metric, and use judge-based scoring only as a secondary/robustness check. Reviewers trust the former far more than the latter.

### 5.1 Metric v2: content, not surface form (cycle 2)

Cycle 1 implemented the recommendation only partially and paid for it. The frozen
metric was *format-sensitive*, and the format sensitivity was not random: it was
systematically aligned with one tier's style.

Measured on the cycle-1 live data (RESULTS.md):

| task | what the cycle-1 metric actually measured | consequence |
|---|---|---|
| reasoning | presence of a literal `Answer:` line | turbo (plain) 0.525 vs ultra (markdown `**Answer:**`) 0.258 - a formatting artefact, not a capability difference |
| code_gen | identifier overlap with the reference solution | a correct implementation with different names scored 0.5 instead of 1.0 |
| factual_qa | reference string appearing anywhere in the output | saturated (all tiers ~0.95-0.98), so the metric could not separate tiers |

Metric v2 is defined as a *pipeline* from raw completion to a scalar quality:

1. **Trim** `trim_continuation`: cut the model's own continuation of the
   conversation (`Human: ...`, `<|im_end|>`, `### Instruction`). The tiers are
   completion-style models served through `/completion`; after answering they
   keep generating the next turn, which used to poison every line-based rule.
2. **Extract** `extract_answer` / `extract_code`: recover the final answer from
   any surface form (`Answer:`, `**Answer:**`, `####`, `\boxed{}`, "the answer
   is", last line) and the program from fenced or bare code.
3. **Verify**:
   * `code_gen`: *execute* the candidate and run the task's unit tests
     (sandboxed subprocess, restricted imports, wall-clock timeout). Quality =
     fraction of tests passed. This is behaviour, not naming, and it is the
     strongest correctness signal available in this setting.
   * `factual_qa` / `reasoning`: normalize the extracted answer (case,
     punctuation, articles, units, thousands separators) and compare it to the
     gold answer semantically (exact, numeric equality, or short containment).
4. **Fall back** to judge scoring on the prompts where tiers disagree, as a
   secondary/robustness metric. *Measured outcome (cycle 2): the tiers cannot
   serve as judges through `/completion`* - they are completion-style models
   that continue the instruction instead of obeying it (ultra spends its token
   budget on a `<think>` trace, turbo's verdicts contradict its own
   explanations; agreement with the primary metric 0.543). The engine's
   `/v1/chat/completions` endpoint does apply a chat template, so the same
   tiers can follow a strict YES/NO instruction there (`scoring/judge.py`,
   `--judge-kind chat`); measured on the v2 oracle (RESULTS 2.5b) that judge
   still parsed only 29/60 replies and scored kappa 0.009, so it is not usable.
   An external OpenAI-compatible grader is also supported (`--judge-kind api`,
   key from `MJOLNIR_JUDGE_API_KEY`) for an unbiased check.
   Raw replies are cached so the validation is reproducible. In either case the
   judge is secondary — agreement/kappa against the primary metric is what is
   reported, and the execution/semantic primary score is never overwritten.

Consequences for the formalization: the quality function `q_i(x)` becomes
*verifiable* rather than stylistic, the oracle label stops collapsing onto the
cheapest tier, and the "quality floor" in Section 4 finally means something a
reviewer can check.

### 5.2 The eval set must not leak

Auditing the cycle-1 prompt set showed it contained only **20 distinct items**
(10 factual, 5 code, 5 reasoning) repeated 6x/12x/12x with cosmetic
`(variant N)` suffixes, and the 70/30 split put variants of the same item on
both sides. Effective sample size was 20, and the held-out score was partly
memorisation. Cycle 2 uses 180 **distinct** items, each in exactly one split,
with gold answers for every reasoning item and unit tests for every code item.

## 6. Routing policy — three variants to compare (ascending complexity)

1. **Heuristic baseline:** route by prompt length / keyword features (e.g., "looks like code" -> turbo, "looks like reasoning" -> ultra). Cheap, no training, sets the floor.
2. **Cascade baseline:** always start at the cheapest tier; escalate to the next tier only if a cheap confidence signal (e.g., entropy of first-token logits, or a short self-consistency check) suggests low quality. This is the standard model-cascade approach — include it because reviewers will ask why you didn't just do this.
3. **Learned router:** a small classifier (logistic regression or tiny MLP over cheap prompt features — length, embedding from a small local encoder, maybe a few structural features) trained on the oracle labels from your eval set. This is the actual contribution; keep it deliberately small so it stays "cheap enough to not defeat the purpose."

The paper's core plot: cost vs. quality, four points/curves (heuristic, cascade, learned, oracle), ideally with a random-routing baseline too as a sanity floor.

### 6.1 Cascade with a task-specific verifier (cycle 2 addition)

The cycle-1 cascade used a surface confidence proxy (output length, repetition,
emptiness) because `/completion` exposes no logits. Measured on live data, that
gate accepts essentially every turbo answer, so the cascade degenerated to
"always turbo" and was indistinguishable from the heuristic baseline.

Metric v2 makes a *verifier* available: for code tasks the task's own unit
tests can be executed against the candidate (tens of milliseconds, versus tens
of seconds of generation), and for QA/reasoning the verifier is the presence of
a well-formed final answer. The verified cascade walks turbo -> vector -> ultra,
pays for every tier it attempts, and stops at the first tier the verifier
accepts. This is the cheapest defensible cascade given the exposed interface,
and it gives the paper a baseline that is not a strawman.

That execution is OFF-POLICY: the attempted tiers' latency and quality come
from the all-tiers oracle, and the verifier is applied in hindsight. The
on-policy counterpart (`harness/run_cascade.py`, issue #2) walks the path on the
hardware: one resident tier at a time, the verifier run on each generated
output, and an eviction+load charged on every escalation (measured in
`harness/switch_cost.json`). It records the tiers attempted, their latencies,
the load times and the final quality per request, and reports the result next
to the off-policy curve on the same prompts. The between-request reset to the
cheap tier is recorded but kept out of the cascade-path cost, so the two curves
are comparable; it is reported as a separate row. For QA/reasoning the runtime
verifier can only check that a final answer is well-formed (the gold is not
available to a router), which is weaker than the code verifier and is exactly
the kind of assumption an on-policy run is meant to expose. The live run
(RESULTS 2.4c) confirmed the off-policy path on 54/54 prompts and showed that
the verifier accepts every well-formed turbo answer on the QA/reasoning slices.

## 7. Using your existing infra as the testbed

- Turbo/vector/ultra already give you three tiers with genuinely different architectures (dense vs. hybrid SSM), not just three sizes of the same model — this is a stronger claim than most routing papers get to make (they usually vary only parameter count).
- Your existing profiling (turbo 96.7% matmul-bound, vector 64.1% dequant-bound) is usable as-is in a "characterizing the tiers" section — this is real preliminary work, not something to redo.
- The known ultra prefill crash on long multi-chunk prompts is worth keeping in your back pocket as a "failure mode of naive routing" anecdote (routing a long prompt to ultra without knowing about its untested prefill path is exactly the kind of blind spot a coverage-blind router has) — don't fix it for this project unless it blocks eval, just note the constraint.
- Your `jayvis_server.exe` HTTP endpoints (`/completion`, `/v1/chat/completions`) mean you already have a uniform interface across tiers — the router just needs to pick which port/process to hit. Minimal engineering lift.

## 8. Minimal experimental design

- **Eval set:** 150-300 prompts, stratified across 2-3 task types (e.g., short factual QA, code generation, open-ended reasoning) — big enough to plot a curve, small enough to hand-label or judge-score in a weekend. (Cycle 2 uses 180 *distinct* items; see Section 5.2 for why "distinct" is the operative word.)
- **Procedure per prompt:** run all three tiers, record latency + quality; this gives you the oracle and the full cost-quality scatter for free.
- **Train/test split:** train router features on ~70%, report the cost-quality curve on the held-out 30%. No item may appear in both splits, not even in a reworded variant.
- **Report:** the four-curve plot (Section 6), a table of tier characterization stats (your existing profiling data), and a short ablation on router feature choice.
- **Metric ablation (added in cycle 2):** every headline number is reported under both the cycle-1 metric and metric v2, because the metric turned out to be the dominant confound.

## 9. Repo structure suggestion

```
/eval_prompts/           # the 150-300 prompt set, tagged by task type
/harness/                # calls jayvis_server.exe endpoints, records (tier, latency, output)
/scoring/                # judge-scoring + task-specific correctness scripts
/router/                 # heuristic.py, cascade.py, learned.py
/analysis/               # notebook producing the cost-quality plot + tables
SPEC.md                  # this file
RESULTS.md               # fill in as you go
```

## 10. Write-up shape (workshop-paper length, 4-6 pages)

1. Motivation (fixed-memory personal deployment is understudied vs. elastic-cloud assumption)
2. Testbed description (your three real, architecturally distinct tiers — this section is your strongest asset, be concrete about it)
3. Formalization (Section 4)
4. Methods (three router variants)
5. Results (the four-curve plot + tier characterization table)
6. Discussion: how much oracle gap remains, where the learned router fails, memory-eviction robustness if you get to it
7. Related work: model cascades, speculative decoding, early-exit networks, mixture-of-depths — cite these as adjacent, argue your fixed-hardware framing is the differentiator

## 11. Realistic timeline

- Week 1: eval prompt set + scoring methodology decided and frozen
- Week 2: harness wired to `jayvis_server.exe`, oracle data collected (all tiers x all prompts)
- Week 3: heuristic + cascade baselines, learned router trained
- Week 4: analysis, plots, write-up draft

## 12. Biggest risks

- **Quality metric is shaky** -> mitigated by Section 5's recommendation to anchor on a correctness-based slice, not just judge scores. *Cycle 2 outcome:* the metric was indeed the dominant confound; Section 5.1 fixes it with execution-based code scoring and semantic answer matching, and Section 5.2 fixes the eval-set leak.
- **Only 3 tiers is a small routing space** -> be upfront about this; frame it as "instantiated at k=3, extendable" rather than pretending it's a large action space.
- **Ultra's untested prefill path could crash mid-eval** -> run ultra's oracle pass first and isolate/skip failures rather than letting it take down the harness.
- **Verbose tiers get truncated at the generation budget** -> cycle 1 measured 128-token answers; the larger tiers spent the budget on the reasoning trace and never emitted a final answer, so verbosity was scored as wrongness. Cycle 2 gives the reasoning prompts an explicit brevity instruction (identical for all tiers) and extracts the final answer from the trace.
