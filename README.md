# MJØLNIR: Memory-constrained Joint Orchestration of Layered Neural Inference Runtimes under Hard RAM Budgets

> *Whosoever routes this query, if he be worthy, shall possess the power of Thor - measured, not simulated.*
> Cost-aware per-query routing across heterogeneous local model tiers on fixed-memory hardware (CPU-only engine).

Working paper title: *The Metric Decides: Measurement Lessons from Cost-Aware Routing Across Heterogeneous Local Model Tiers under a Hard RAM Budget* (`PAPER.md`, LaTeX in `paper.tex`)

## One-line pitch

Given a fixed, small memory budget and locally-hosted models with very different cost/quality/architecture profiles (dense transformer vs hybrid SSM), learn a routing policy `r(x) -> tier` per query and measure how close it gets to the oracle Pareto frontier - using real hardware numbers.

## Tiers (testbed)

| equivalent tier | model | arch | ctx |
|------|-------|------|-----|
| turbo | turbo model, one file | dense, matmul-bound | 32768 |
| vector | vector model, 6 shards | sharded dense, dequant-bound | 131072 |
| ultra | ultra model, 7 shards | hybrid SSM/attention with MTP | 1048576 |

Models are referred to only by their tier roles; the comparison is tier-level.

One CPU-only local engine under a fixed system-RAM budget (~34 GB total on the testbed laptop; the NVIDIA T500 GPU is present but unused by the engine). Uniform HTTP interface: `GET /health`, `POST /completion`, `POST /v1/chat/completions` (default ports 8080/8081/8082).

## Repo layout

```
eval_prompts/  # build_prompts.py      -> cycle-1 set (180 rows, 20 distinct items)
               # build_prompts_v2.py   -> cycle-2 set: 180 DISTINCT items
               #                         (60 factual / 60 code / 60 reasoning),
               #                         gold answers for reasoning, unit tests for code
               # build_legacy_gold.py  -> gold + tests for the cycle-1 base items
harness/       # run_oracle.py  - all tiers x all prompts, latency + output
               # run_cycle2.ps1 - scripted live cycle for the v2 prompt set
               # finalize_cycle2.ps1 - merge + score + train + plot + report in one go
               # run_cascade.py / run_cascade.ps1 - ON-POLICY verified cascade
               #   (real tier switches, verifier at runtime, per-request record)
               # switch_cost.json - measured eviction+load cost per tier
scoring/       # score.py      - correctness primary (metric v2), judge secondary
               # extract.py    - format-neutral answer/code extraction + semantic matching
               # exec_tests.py - sandboxed execution of candidate code against unit tests
router/        # heuristic.py, cascade.py (confidence gate + verified gate), learned.py,
               # budget_router.py (cost-aware router, quality/cost frontier)
analysis/      # make_plot.py       - cost vs quality
               # report.py          - regenerates every RESULTS table from live data
               # report_cascade.py  - on-policy vs off-policy cascade, same prompts
               # tier_table.py      - per-tier latency/throughput table
tests/         # test_mjolnir.py - unit checks (also run in CI)
SPEC.md        # full spec
RESULTS.md     # numbers as they land
PAPER.md       # working-paper narrative (measurement-first)
paper.tex      # LaTeX version for workshop / arXiv
DATA.md        # manifest of the committed live measurements (off-site backup)
```

The live measurements are committed (raw completions, scores, figures, engine
logs) so the only copy of the hardware data is not the local disk - see
`DATA.md` for the manifest and how each file was produced.

## Quality metric (v2)

The cycle-1 metric was partly measuring output *format* (it required a literal
`Answer:` line and scored code by identifier overlap with the reference), which
made the oracle collapse onto turbo. The v2 metric separates content from
surface form:

* `trim_continuation` cuts the model's own conversation continuation
  (`Human: ...`) - the tiers are completion-style models and keep talking.
* `extract_answer` / `extract_code` pull the answer or the program out of any
  surface form (`Answer:`, `**Answer:**`, `\boxed{}`, fenced or bare code).
* `normalize_answer` + `answer_match` compare the extracted answer with the
  gold answer semantically (case, punctuation, articles, units, thousands
  separators, numeric equality).
* code tasks are scored by **executing** the candidate against the task's unit
  tests, not by comparing it with the reference solution.

The cycle-1 metric is still available for comparison: `--metric legacy`.

## Repro

Primary collection (few-shot framing + strict matching; the legacy bare-prompt
cycle-2 data is kept for comparison). Twenty-three distinct trials that truncated
or misformatted were regenerated with stricter frames / larger budgets; eighteen
that improved were patched across three rounds, each carrying a `"regen"` label
(`fewshot2` or `chatml-2048`). Ultra's ranking is budget-dependent:
it is strongest overall once allowed to finish reasoning.

```bash
python eval_prompts/build_prompts_v2.py          # -> eval_prompts/prompts_v2.jsonl
# live collection: one tier resident at a time (fixed RAM budget), uniform eval operating point
powershell -File harness/run_cycle2.ps1           # turbo -> vector -> ultra -> merge
#   -> harness/oracle_v2_fewshot.jsonl ; -Framing raw -> harness/oracle_v2.jsonl
python scoring/score.py --in harness/oracle_v2_fewshot.jsonl \
    --out scoring/scores_v2_fewshot.jsonl --metric v2 --match strict
python analysis/check_fewshot.py                 # integrity audit
python analysis/framing_compare.py               # raw vs framed quality / answer shape
python analysis/report.py --in harness/oracle_v2_fewshot.jsonl \
    --scores scoring/scores_v2_fewshot.jsonl --out analysis/report_fewshot.md \
    --json analysis/results_fewshot.json
python router/learned.py --scores scoring/scores_v2_fewshot.jsonl
python analysis/make_plot.py --scores scoring/scores_v2_fewshot.jsonl
```

**Prompt framing matters.** The tiers are served through raw `/completion` and
behave like base-style continuers: with a bare prompt, vector invents follow-up
Q&A and ultra emits multiple-choice quizzes, which the lenient matcher then
partly credited. `/v1/chat/completions` on this engine does **not** apply a chat
template (system messages are ignored), so a system prompt cannot fix it.
`harness/prompt_format.py` therefore wraps each task prompt in a two-example
answer frame and returns turn-end stop tokens. All harnesses default to
`--framing fewshot`; `--framing fewshot2` is a stricter variant (explicit "start
with the work, never write `<think>`") used only to regenerate misformatted
trials; `--framing chatml` adds native markers with a large budget; and
`--framing nothink` reproduces the native `enable_thinking=false` prefix
(an empty `<think></think>` after the assistant marker). `--framing raw`
reproduces the legacy cycle-2 collection.

On-policy cascade on the primary data (needs the live engine and
`harness/switch_cost.json`):

```bash
powershell -File harness/run_cascade.ps1 -Framing fewshot -Match strict
# -> harness/cascade_onpolicy_fewshot_strict.jsonl
python analysis/report_cascade.py \
    --onpolicy harness/cascade_onpolicy_fewshot_strict.jsonl \
    --scores scoring/scores_v2_fewshot.jsonl \
    --out analysis/cascade_report_fewshot_strict.md \
    --json analysis/cascade_results_fewshot_strict.json
```

The on-policy harness starts with turbo resident, generates, runs the task
verifier at runtime, and only on rejection kills the resident tier and loads
the next one. It records every attempt (tier, generation latency, measured load
time, verifier verdict, metric-v2 quality) and the reset-to-turbo cost between
requests. `report_cascade.py` places those numbers next to the off-policy
cascade on the **same** prompts. `--mock` exercises the same pipeline with
synthetic outputs; mock rows are labelled and are not results.

Cycle 1 (legacy prompt set and metric):

```bash
python eval_prompts/build_prompts.py
# live collection: one tier resident at a time (fixed RAM budget), uniform eval operating point
powershell -File harness/bringup.ps1 -Tier turbo  -EvalCtx 2048   # wait for HEALTHY
python harness/run_oracle.py --prompts eval_prompts/prompts.jsonl --out harness/oracle_turbo.jsonl  --tiers turbo  --n-predict 128 --timeout 300
powershell -File harness/bringup.ps1 -Tier turbo -Kill
powershell -File harness/bringup.ps1 -Tier vector -EvalCtx 2048
python harness/run_oracle.py --prompts eval_prompts/prompts.jsonl --out harness/oracle_vector.jsonl --tiers vector --n-predict 128 --timeout 600
powershell -File harness/bringup.ps1 -Tier vector -Kill
powershell -File harness/bringup.ps1 -Tier ultra  -EvalCtx 2048
python harness/run_oracle.py --prompts eval_prompts/prompts.jsonl --out harness/oracle_ultra.jsonl --tiers ultra  --n-predict 128 --timeout 600
powershell -File harness/bringup.ps1 -Tier ultra -Kill
python harness/merge_tiers.py --out harness/oracle.jsonl
python scoring/score.py --in harness/oracle.jsonl --out scoring/scores.jsonl --metric legacy
```

Re-score the cycle-1 LIVE data under the v2 metric (the gold lookup supplies the
answers and unit tests for the 20 cycle-1 base items):

```bash
python eval_prompts/build_legacy_gold.py
python scoring/score.py --in harness/oracle.jsonl --out scoring/scores_v2_legacy.jsonl --metric v2 --gold eval_prompts/legacy_gold.json
```

No live servers? Exercise the full pipeline with deterministic synthetic
tier outputs (pipeline validation only - NOT for RESULTS.md numbers):

```bash
python harness/run_oracle.py --out harness/oracle_smoke.jsonl --mock
python scoring/score.py --in harness/oracle_smoke.jsonl --out scoring/scores_smoke.jsonl
python router/learned.py --scores scoring/scores_smoke.jsonl
python analysis/make_plot.py --scores scoring/scores_smoke.jsonl
```

Missing baselines and bootstrap CIs from the committed scores (no GPU):
`python analysis/review_baselines.py` → `analysis/baselines.md` / `.json`.
Metric ablations (strict matching, no `repair_code`) re-score the committed raw
completions with no generation: `python analysis/metric_ablation.py` →
`analysis/metric_ablation.md` / `.json`.

Unit checks (no GPU, no servers): `python tests/test_mjolnir.py`.

Optional judge-based secondary scoring (SPEC 5). The cycle-2 `/completion`
judge failed; the local tiers' `/v1/chat/completions` endpoint does apply a
chat template, so a strict YES/NO instruction is followed:

```bash
# local chat judge (bring a tier up first; turbo is fastest)
python scoring/score.py --in harness/oracle_v2.jsonl --out scoring/scores_v2_judge_chat.jsonl \
    --judge-kind chat --judge-url http://127.0.0.1:8080 --judge-mode all --judge-max 60 \
    --judge-cache scoring/judge_calls.jsonl --judge-report analysis/judge_report.json

# external OpenAI-compatible grader (key read from $MJOLNIR_JUDGE_API_KEY)
python scoring/score.py --in harness/oracle_v2.jsonl --out scoring/scores_v2_judge_api.jsonl \
    --judge-kind api --judge-model gpt-4.1-mini --judge-mode all --judge-max 60

# reproduce the run behind RESULTS 2.5b, with zero calls from the committed cache
python scoring/score.py --in harness/oracle_v2.jsonl --out scoring/scores_v2_judge_chat_offline.jsonl \
    --judge-kind chat --judge-mode all --judge-max 60 --judge-max-chars 600 \
    --judge-max-tokens 48 --judge-cache scoring/judge_calls.jsonl --judge-offline

# reproduce the legacy negative result
python scoring/score.py --in harness/oracle_v2.jsonl --out scoring/scores_v2_judge.jsonl \
    --judge-kind completion --judge-url http://127.0.0.1:8082 --judge-max 60
```

`--judge-cache` writes raw replies so a run can be re-scored with
`--judge-offline` and no network/API cost. Agreement and Cohen's kappa against
the primary metric are printed and written to `--judge-report`. Judge verdicts
are secondary: the primary quality is never overwritten.

Measured outcome (RESULTS 2.5b): the local chat judge parsed only 29/60 replies
and reached chance-level agreement (kappa 0.009), so an external grader is
still needed; the `api` backend is ready but untested here (no key configured).

See `SPEC.md` for formalization (tiers, budget B, router, oracle upper bound) and `RESULTS.md` for live numbers.

## Status

Cycle 2 complete: the quality metric was rebuilt (format-neutral extraction +
execution-based code scoring), the eval set was replaced with 180 distinct items
(cycle 1 had only 20 distinct items repeated with cosmetic variants, which also
leaked across the train/test split), and a fresh live oracle cycle was collected
on the new prompt set (540/540 tier-runs, zero errors, 2026-11-11).

Headline numbers on the held-out split (primary few-shot collection, strict
metric): random routing 0.971, oracle 0.995. **always-ultra matches the ceiling
at 0.995** for 32.0 s; the verifier-gated cascade reaches 0.903 (−275% of the
oracle gap) and the budgeted cost-aware router 0.897 for 18.5 s. The heuristic
and the oracle-tier classifier are also below random. The eval set is saturated:
per-query routing has no measurable quality headroom here — the only wins are on
cost. The measured eviction cost (3.9 s turbo / 11.3 s vector / 11.3 s ultra)
adds +2.8% to the cascade. Full tables in RESULTS.md; every number regenerates
from committed data and is checked in CI (`analysis/verify_results.py`).

The on-policy cascade for #2 was re-run on the primary data (54/54 requests,
zero errors): it picked the same tier as the off-policy model on every prompt and
reached the same quality (0.903), with only 2/54 escalations. Both sides were
re-scored with the same metric. The harness and report are mock-tested in CI;
no synthetic
numbers are published.

## Next steps (filed as issues)

* [#2 On-policy evaluation of the verified cascade](https://github.com/JBRProjects/mjolnir-hard-vram-routing/issues/2) - **done** (live run 2026-11-27: 54/54 requests, path and quality match off-policy); a stronger QA/reasoning verifier would be the next refinement.
* [#3 Eval set v3](https://github.com/JBRProjects/mjolnir-hard-vram-routing/issues/3) - more distinct items, harder slices, longer prompts, a long-context slice. **Bottleneck**: the T4 replication (RESULTS 2.8) saturates v2 too - turbo fails 1/54 test rows - so routing headroom requires harder items, not more routers.
* [#4 Judge-based secondary metric](https://github.com/JBRProjects/mjolnir-hard-vram-routing/issues/4) - **resolved as a negative result**: completion judge, chat-templated local judge (kappa 0.009) both fail; the external-API backend is written but untested (no key configured).

## Note

Just in clear it wasn't obvious - MJOLNIR is a play on words, not an actual hammer. :)
