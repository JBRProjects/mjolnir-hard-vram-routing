## Metric-v2 ablations on the committed oracle (no new generation)

Input: `harness/oracle_v2_fewshot.jsonl` (180 prompts x 3 tiers). Standard-variant drift against `scoring/scores_v2_fewshot_lenient.jsonl`: **0** tier-runs.

| variant | turbo | vector | ultra | changed tier-runs vs standard |
|---|---|---|---|---|
| v2 (standard) | 0.931 | 0.975 | 0.991 | 0 |
| v2 strict | 0.931 | 0.975 | 0.991 | 0 |
| v2 no-repair | 0.931 | 0.975 | 0.991 | 0 |
| v2 strict + no-repair | 0.931 | 0.975 | 0.991 | 0 |

### Per-task detail

| variant | task | turbo | vector | ultra |
|---|---|---|---|---|
| v2 (standard) | code_gen | 0.925 | 0.974 | 0.990 |
| v2 (standard) | factual_qa | 0.950 | 0.983 | 1.000 |
| v2 (standard) | reasoning | 0.917 | 0.967 | 0.983 |
| v2 strict | code_gen | 0.925 | 0.974 | 0.990 |
| v2 strict | factual_qa | 0.950 | 0.983 | 1.000 |
| v2 strict | reasoning | 0.917 | 0.967 | 0.983 |
| v2 no-repair | code_gen | 0.925 | 0.974 | 0.990 |
| v2 no-repair | factual_qa | 0.950 | 0.983 | 1.000 |
| v2 no-repair | reasoning | 0.917 | 0.967 | 0.983 |
| v2 strict + no-repair | code_gen | 0.925 | 0.974 | 0.990 |
| v2 strict + no-repair | factual_qa | 0.950 | 0.983 | 1.000 |
| v2 strict + no-repair | reasoning | 0.917 | 0.967 | 0.983 |
