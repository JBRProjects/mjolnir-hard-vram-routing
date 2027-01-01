# DATA — what is in this repo, and how it was produced

The live measurements are committed here as an off-site backup: the raw oracle
completions exist nowhere else (they were produced on one consumer GPU, one
tier resident at a time). Everything in this file is regenerable from the
scripts, but regenerating it means another multi-hour GPU run, so the data is
kept in the repository.

## Machine and operating point

* one laptop, CPU-only inference engine, fixed system-RAM budget (~34 GB total); one tier resident at a time
  (vector/ultra are sequential-only under 4 GB — see SPEC §12 / RESULTS "Failure log");
* uniform evaluation operating point for every tier and every cycle:
  `-c 2048 -b 256 -ub 256 -t 4 -tb 4 -np 1`, temperature 0, `n_predict` 128,
  `cache_prompt` on, ports 8080/8081/8082;
* the tiers are served through `/completion`; they are completion-style models,
  so raw outputs contain the model's own continuation of the conversation
  (`Human: ...`). That noise is trimmed at scoring time, not at collection time
  (the raw text is preserved here).

## T4 replication dataset (`colab/t4_full_run.ipynb`, collected 2026-11-30)

A third, independent collection: stock llama.cpp (commit recorded in
`harness/t4_run_config.json`) on a Colab Tesla T4, public HuggingFace
Q4_K_M weights (Qwen2.5-3B-Instruct / DeepSeek-R1-Qwen3-8B / Qwythos-9B),
native chat markers with thinking enabled, temperature 0.6, seed 20261130,
`n_predict` 2048, `-c 4096`, one tier resident at a time, **no per-row repairs**.
Same 180 v2 prompts. This dataset is **not comparable** to the jayvis-engine
collections (different models, engine, framing and sampling) - it is a
replication of the saturation result under a different protocol.

| file | contents |
|---|---|
| `harness/oracle_t4.jsonl` | merged T4 oracle, 180 prompts x 3 tiers, zero errors |
| `harness/t4_{turbo,vector,ultra}.jsonl` | per-tier solo passes |
| `harness/t4_run_config.json` | seed, temperature, models, commits, GPU |
| `harness/t4_server_{turbo,vector,ultra}.log` | raw llama-server logs |
| `scoring/scores_t4.jsonl` | T4 oracle re-scored with the current repo scorer (metric v2) |
| `scoring/scores_t4_notebook.jsonl` | scores as produced inside the notebook (kept for provenance; its scorer under-credited the reasoning models - see RESULTS 2.8) |

## Eval v3 pilot (`harness/run_pilot_v3.ps1`, collected 2026-12-31)

45 calibration items (`eval_prompts/prompts_v3_pilot.jsonl`) at the primary
few-shot operating point (`-c 2048`, temperature 0, `n_predict` 128, jayvis
engine, one tier resident at a time): 135/135 tier-runs successful.

| file | contents |
|---|---|
| `harness/oracle_v3pilot.jsonl` | merged pilot oracle (45 x 3 tiers) |
| `harness/oracle_v3pilot_{turbo,vector,ultra}.jsonl` | per-tier solo passes |
| `scoring/scores_v3pilot.jsonl` | pilot scores, metric v2 strict (`--match strict`) |
| `analysis/pilot_calibration.md` / `.json` | per-slice discrimination verdicts (`analysis/pilot_calibration.py`) |

## Live oracle data (raw completions + measured latency)

| file | cycle | contents |
|---|---|---|
| `harness/oracle.jsonl` | 1 | merged cycle-1 oracle, 180 prompts x 3 tiers (540 runs) |
| `harness/oracle_turbo.jsonl` | 1 | cycle-1 turbo pass (solo-tier file) |
| `harness/oracle_vector.jsonl` | 1 | cycle-1 vector pass |
| `harness/oracle_ultra.jsonl` | 1 | cycle-1 ultra pass |
| `harness/oracle_v2.jsonl` | 2 | merged cycle-2 oracle, 180 distinct prompts x 3 tiers (540 runs, zero errors); **raw framing** (bare prompt) |
| `harness/oracle_v2_turbo.jsonl` | 2 | cycle-2 turbo pass (raw framing) |
| `harness/oracle_v2_vector.jsonl` | 2 | cycle-2 vector pass (raw framing) |
| `harness/oracle_v2_ultra.jsonl` | 2 | cycle-2 ultra pass (raw framing) |
| `harness/oracle_v2_fewshot.jsonl` | 3 | merged re-collection with the two-example task frame + stop tokens (540 runs) |
| `harness/oracle_v2_fewshot_turbo.jsonl` | 3 | few-shot turbo pass |
| `harness/oracle_v2_fewshot_vector.jsonl` | 3 | few-shot vector pass |
| `harness/oracle_v2_fewshot_ultra.jsonl` | 3 | few-shot ultra pass |
| `harness/regen_ultra.jsonl` | 4 | 11 ultra trials regenerated with the stricter `fewshot2` frame (misformatting/overrun repair) |
| `harness/regen_turbo.jsonl` | 4 | one turbo code trial regenerated with the same frame |
| `harness/regen_ultra_chatml.jsonl` | 5 | 12 ultra failures re-run with native ChatML markers and a 2048-token budget |
| `harness/nothink_ultra.jsonl` | 6 | 5 remaining ultra failures re-run with the model's native "thinking off" prefix |
| `analysis/patch_nothink.py` | patches the ultra rows improved by that prefix |
| `analysis/patch_chatml.py` | patches only the ultra trials that improved under that budget |
| `harness/vector_recheck.jsonl` | 5 | 12 random vector prompts re-run live; all 12 completions byte-identical to the committed data (determinism check) |
| `harness/chatml_probe_turbo.jsonl` | 6 | 12 test prompts re-run on turbo with ChatML + 2048 (counterfactual probe) |
| `harness/chatml_probe_vector.jsonl` | 6 | same 12 prompts on vector with ChatML + 2048 (counterfactual probe) |
| `harness/chatml_probe_ultra.jsonl` | 6 | same 12 prompts on ultra with ChatML + 2048 (counterfactual probe) |
| `analysis/chatml_tables.md` | two tables: generic 12-prompt comparison across tiers, and ultra's own 12 failures |
| `analysis/chatml_tables.json` | machine-readable snapshot of both tables |

Row format: `{id, task, prompt, reference, split, fn, tests, framing, tiers}`
where `tests` holds the unit tests of a code item (args + expected value),
`framing` is `raw`, `fewshot` or `mock`, and each tier entry holds
`{content, latency_ms, tokens_cached, timings, error}`.
`latency_ms` is wall-clock around the HTTP request, `timings` is the engine's own
report (`predicted_per_second` etc.).

Reproduction: `powershell -File harness/run_cycle2.ps1` (few-shot framing,
cycle 3), `-Framing raw` for the cycle-2 file, `harness/run_oracle.py` +
`harness/merge_tiers.py` (cycle 1).

## Scores (metric output)

| file | produced by |
|---|---|
| `scoring/scores.jsonl` | `scoring/score.py --in harness/oracle.jsonl --metric legacy` (cycle-1 metric) |
| `scoring/scores_v2.jsonl` | `scoring/score.py --in harness/oracle_v2.jsonl --metric v2` (legacy bare-prompt data, lenient matching) |
| `scoring/scores_v2_fewshot.jsonl` | primary: `--in harness/oracle_v2_fewshot.jsonl --metric v2 --match strict` (few-shot framing, strict matching) |
| `scoring/scores_v2_fewshot_lenient.jsonl` | same collection with `--match lenient` (ablation only) |
| `scoring/scores_v2_legacy.jsonl` | cycle-1 completions re-scored under metric v2 with the reconstructed gold (`eval_prompts/legacy_gold.json`) — the metric ablation |
| `scoring/scores_v2_judge.jsonl` | `scoring/score.py --judge-kind completion ...` (legacy cycle-2 negative result) |
| `scoring/scores_v2_judge_chat.jsonl` | `--judge-kind chat --judge-mode all` (local tier, chat template applied; 60 calls, 29 parsable) |
| `scoring/scores_v2_judge_api.jsonl` | `--judge-kind api` (external grader; only if an API key is configured) |
| `scoring/scores_t4.jsonl` | T4 oracle re-scored locally with the current scorer (`--metric v2`); supersedes the notebook's own scores (see the T4 section above) |
| `scoring/judge_calls.jsonl` | raw judge replies keyed by a hash of the chat messages (`--judge-cache`) |
| `analysis/judge_report.json` | agreement/kappa and call statistics (`--judge-report`) |

The chat-judge verdicts are reproducible offline: each cache entry stores the
raw reply keyed by a hash of the exact chat messages, so
`--judge-cache scoring/judge_calls.jsonl --judge-offline` replays the same 29
verdicts with no calls. The `api` backend is provided but untested here (no
grader key configured), so `scoring/scores_v2_judge_api.jsonl` is not committed.

Row format: `{id, task, split, prompt, reference, metric, fn, tests, tiers,
oracle, best_quality}`; each tier entry holds `{quality, latency_ms, error,
confidence}` plus the extracted artefacts (`answer` / `code`), the unit-test
detail and the judge verdict when available.

## Router outputs and figures

| file | contents |
|---|---|
| `router/learned_preds.jsonl` | learned router predictions per test id (`{id, pred, oracle}`) |
| `router/budget_curve.json` | cost-aware learned router's quality/cost frontier (`lambda` sweep) |
| `analysis/results.json` | machine-readable snapshot of the legacy bare-prompt numbers |
| `analysis/results_fewshot.json` | primary snapshot of the framed collection (strict matching) |
| `analysis/report_fewshot.md` | full report regenerated from the framed data (`analysis/report.py`) |
| `analysis/baselines.md` | legacy bare-prompt baselines with bootstrap CIs |
| `analysis/baselines.json` | machine-readable snapshot of the legacy baseline/CI table |
| `analysis/baselines_fewshot.md` | baselines with bootstrap CIs on the primary few-shot data |
| `analysis/baselines_fewshot.json` | machine-readable snapshot of the primary baseline/CI table |
| `analysis/metric_ablation_fewshot.md` | strict / no-repair ablation on the primary few-shot data |
| `analysis/metric_ablation_fewshot.json` | machine-readable snapshot of that ablation |
| `analysis/framing_compare.md` | raw bare-prompt vs few-shot framing audit (quality and answer shape) |
| `analysis/framing_compare.json` | machine-readable snapshot of the framing audit |
| `analysis/check_fewshot.json` | integrity audit of the framed collection |
| `analysis/patch_regens.py` | patches the 10 targeted regenerated trials into the framed oracle |
| `analysis/rescore_cascade.py` | re-scores stored cascade completions when the metric changes (offline) |
| `analysis/table.md` | policy comparison, per-task quality, oracle distribution, frontier |
| `analysis/report.md` | the full report regenerated from live data (`analysis/report.py`) |
| `analysis/cost_quality.png` | the cost-vs-quality plot (core figure) |
| `harness/switch_cost.json` | measured tier eviction+load cost per tier (`measure_switch.ps1`) |

## On-policy cascade data (issue #2)

| file | produced by |
|---|---|
| `harness/cascade_onpolicy.jsonl` | `harness/run_cascade.ps1` (legacy bare-prompt live run) |
| `harness/cascade_onpolicy_fewshot_strict.jsonl` | primary live cascade: `run_cascade.ps1 -Framing fewshot -Match strict` |
| `analysis/cascade_report_fewshot_strict.md` | on-policy vs off-policy on the primary data |
| `analysis/cascade_results_fewshot_strict.json` | machine-readable snapshot of the first framed cascade comparison |
| `analysis/cascade_report.md` | `analysis/report_cascade.py` (on-policy vs off-policy, same prompts) |
| `analysis/cascade_results.json` | machine-readable snapshot of that comparison |

Row format: `{id, task, prompt, split, reference, fn, tests, mode, attempts,
final_tier, final_quality, gen_ms, switch_ms, reset_ms, setup_ms, total_ms,
total_with_reset_ms}`. Each `attempts` entry holds `{tier, latency_ms, load_ms,
accepted, quality, error, content, timings}`: `latency_ms` is wall-clock around
the HTTP generation, `load_ms` is the measured eviction+resident-load time when
the tier was switched into memory (zero for the first tier of a request),
`accepted` is the runtime verifier verdict, and `quality` is metric-v2 on the
actual generated output. `reset_ms` is the cost of making turbo resident again
before the next request; `setup_ms` is the very first load of the run. Neither
is charged to the cascade path, but both are recorded. `mode` is `live` for
the committed data; mock rows say `mock` and are never results.

Collected 2026-11-27 on the held-out split (54 requests, 54 turbo + 8 vector +
8 ultra generations, zero errors). The harness is also mock-tested in CI; mock
rows are labelled `mock` in `mode` and are never part of the committed live
file.

## Verification

The published numbers are not hand-copied: they are regenerated from the
committed data and checked in CI.

```
python analysis/verify_results.py            # recompute the analysis tables and
                                             # compare with analysis/results.json
python analysis/verify_results.py --rescore  # also re-run the metric on the
                                             # committed oracle data (~3 min) and
                                             # check it reproduces the committed scores
```

When the live on-policy files are present, `verify_results.py` also recomputes
`analysis/cascade_results.json` from `harness/cascade_onpolicy.jsonl` and fails
if the published on-policy numbers drift (or if the snapshot says `mock`).

## Engine logs

`harness/tier_{turbo,vector,ultra}.log` are the raw server logs of the live
runs (request bodies, prefill/decode timings, cache hits). They are kept as
evidence for the tier characterization and for the failure log; the cycle-1
`harness/{turbo,vector,ultra}_pass.log` files are the older bring-up logs.

## Not committed

* mock/smoke artifacts (`harness/oracle_smoke*.jsonl`, `scoring/scores_smoke*.jsonl`,
  `harness/cascade_onpolicy_smoke.jsonl`, `analysis/cascade_report_smoke.md`,
  `analysis/cascade_results_smoke.json`):
  deterministic synthetic outputs for pipeline validation only — they are NOT
  results and are regenerable with `harness/run_oracle.py --mock` /
  `harness/run_cascade.py --mock`;
* `harness/cascade_bringup.log`: stdout of tier start/stop during a cascade run;
* `*.pid`, `*.log.err`: stale process ids and empty stderr logs;
* the engine, the model weights and the proprietary backend (`*.exe`, `*.gguf`,
  `core/`, `build-jve/`, ...) — closed for now, never pushed.
