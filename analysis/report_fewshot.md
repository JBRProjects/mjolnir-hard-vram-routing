## Report: `oracle_v2_fewshot.jsonl` / `scores_v2_fewshot.jsonl`

Prompts: 180 (test split: 54)


### Tier characterization

| tier | runs | errors | avg latency (s) | median (s) | p90 (s) | avg tok/s |
|---|---|---|---|---|---|---|
| turbo | 180 | 0 | 16.7 | 16.3 | 26.7 | 1.54 |
| vector | 180 | 0 | 37.1 | 34.2 | 55.7 | 1.00 |
| ultra | 180 | 0 | 31.6 | 32.4 | 51.6 | 1.13 |

### Per-task quality (all prompts)

| task | turbo | vector | ultra |
|---|---|---|---|
| code_gen | 0.912 | 0.974 | 0.924 |
| factual_qa | 0.867 | 0.883 | 0.867 |
| reasoning | 0.917 | 0.967 | 0.800 |

### Oracle tier distribution

| tier | count | share |
|---|---|---|
| turbo | 168 | 0.933 |
| vector | 9 | 0.050 |
| ultra | 3 | 0.017 |

### Oracle tier distribution per task

| task | turbo | vector | ultra |
|---|---|---|---|
| code_gen | 53 (0.88) | 4 (0.07) | 3 (0.05) |
| factual_qa | 59 (0.98) | 1 (0.02) | 0 (0.00) |
| reasoning | 56 (0.93) | 4 (0.07) | 0 (0.00) |

Measured tier load/eviction cost (ms): turbo=3880, vector=11260, ultra=11310


Cost-aware learned router: lambda=0.05 selected on the training split (budget 22011 ms = 1.2x the train-split oracle cost).


### Router comparison (held-out test split)

| policy | avg cost (ms) | quality | oracle-gap captured (%) |
|---|---|---|---|
| random | 37814.5 | 0.878 | 0.0% |
| heuristic | 40886.1 | 0.878 | 0.0% |
| cascade (confidence gate) | 26981.9 | 0.860 | -42.9% |
| cascade (verified gate) | 29390.9 | 0.847 | -71.4% |
| learned | 16890.1 | 0.841 | -85.7% |
| oracle | 18415.5 | 0.921 | 100.0% |
| cascade (verified gate + tier switch) | 30226.8 | 0.847 | -71.4% |
| learned (cost-aware, budgeted) | 31364.2 | 0.841 | -85.7% |

### Cost-aware learned router: quality/cost frontier (sklearn-logreg (n=378))

| cost penalty lambda | avg cost (ms) | quality | tier mix |
|---|---|---|---|
| 0.00 | 42805.7 | 0.897 | turbo:0, vector:54, ultra:0 |
| 0.05 | 31364.2 | 0.841 | turbo:41, vector:13, ultra:0 |
| 0.10 | 17071.7 | 0.841 | turbo:52, vector:2, ultra:0 |
| 0.20 | 16524.4 | 0.841 | turbo:54, vector:0, ultra:0 |
| 0.40 | 16524.4 | 0.841 | turbo:54, vector:0, ultra:0 |
| 0.80 | 16524.4 | 0.841 | turbo:54, vector:0, ultra:0 |
| 1.60 | 16524.4 | 0.841 | turbo:54, vector:0, ultra:0 |

### Router feature ablation (held-out split)

| feature subset | agreement | avg cost (ms) | quality | capture (%) |
|---|---|---|---|---|
| length only | 0.907 | 16524.4 | 0.841 | -39.3% |
| task keywords only | 0.907 | 16524.4 | 0.841 | -39.3% |
| surface ratios only | 0.907 | 16524.4 | 0.841 | -39.3% |
| all features | 0.889 | 16927.9 | 0.841 | -39.3% |