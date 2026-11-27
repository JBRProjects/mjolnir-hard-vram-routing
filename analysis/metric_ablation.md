## Metric-v2 ablations on the committed oracle (no new generation)

Input: `harness/oracle_v2.jsonl` (180 prompts x 3 tiers). Standard-variant drift against `scoring/scores_v2.jsonl`: **0** tier-runs.

| variant | turbo | vector | ultra | changed tier-runs vs standard |
|---|---|---|---|---|
| v2 (standard) | 0.786 | 0.476 | 0.900 | 0 |
| v2 strict | 0.592 | 0.231 | 0.550 | 142 |
| v2 no-repair | 0.763 | 0.444 | 0.884 | 15 |
| v2 strict + no-repair | 0.568 | 0.200 | 0.534 | 157 |

### Per-task detail

| variant | task | turbo | vector | ultra |
|---|---|---|---|---|
| v2 (standard) | code_gen | 0.659 | 0.143 | 0.968 |
| v2 (standard) | factual_qa | 0.917 | 0.733 | 0.917 |
| v2 (standard) | reasoning | 0.783 | 0.550 | 0.817 |
| v2 strict | code_gen | 0.659 | 0.143 | 0.968 |
| v2 strict | factual_qa | 0.383 | 0.300 | 0.133 |
| v2 strict | reasoning | 0.733 | 0.250 | 0.550 |
| v2 no-repair | code_gen | 0.588 | 0.050 | 0.918 |
| v2 no-repair | factual_qa | 0.917 | 0.733 | 0.917 |
| v2 no-repair | reasoning | 0.783 | 0.550 | 0.817 |
| v2 strict + no-repair | code_gen | 0.588 | 0.050 | 0.918 |
| v2 strict + no-repair | factual_qa | 0.383 | 0.300 | 0.133 |
| v2 strict + no-repair | reasoning | 0.733 | 0.250 | 0.550 |
