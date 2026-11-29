## Metric-v2 ablations on the committed oracle (no new generation)

Input: `harness/oracle_v2.jsonl` (180 prompts x 3 tiers). Standard-variant drift against `scoring/scores_v2.jsonl`: **0** tier-runs.

| variant | turbo | vector | ultra | changed tier-runs vs standard |
|---|---|---|---|---|
| v2 (standard) | 0.798 | 0.503 | 0.906 | 0 |
| v2 strict | 0.592 | 0.248 | 0.550 | 147 |
| v2 no-repair | 0.774 | 0.472 | 0.889 | 15 |
| v2 strict + no-repair | 0.568 | 0.217 | 0.534 | 162 |

### Per-task detail

| variant | task | turbo | vector | ultra |
|---|---|---|---|---|
| v2 (standard) | code_gen | 0.659 | 0.143 | 0.968 |
| v2 (standard) | factual_qa | 0.950 | 0.817 | 0.933 |
| v2 (standard) | reasoning | 0.783 | 0.550 | 0.817 |
| v2 strict | code_gen | 0.659 | 0.143 | 0.968 |
| v2 strict | factual_qa | 0.383 | 0.350 | 0.133 |
| v2 strict | reasoning | 0.733 | 0.250 | 0.550 |
| v2 no-repair | code_gen | 0.588 | 0.050 | 0.918 |
| v2 no-repair | factual_qa | 0.950 | 0.817 | 0.933 |
| v2 no-repair | reasoning | 0.783 | 0.550 | 0.817 |
| v2 strict + no-repair | code_gen | 0.588 | 0.050 | 0.918 |
| v2 strict + no-repair | factual_qa | 0.383 | 0.350 | 0.133 |
| v2 strict + no-repair | reasoning | 0.733 | 0.250 | 0.550 |
