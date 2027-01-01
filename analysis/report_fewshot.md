## Report: `oracle_v2_fewshot.jsonl` / `scores_v2_fewshot.jsonl`

Prompts: 180 (test split: 54)


### Tier characterization

| tier | runs | errors | avg latency (s) | median (s) | p90 (s) | avg tok/s |
|---|---|---|---|---|---|---|
| turbo | 180 | 0 | 16.7 | 16.3 | 26.7 | 1.54 |
| vector | 180 | 0 | 37.1 | 34.2 | 55.7 | 1.00 |
| ultra | 180 | 0 | 37.2 | 32.5 | 52.7 | 1.16 |

### Per-task quality (all prompts)

| task | turbo | vector | ultra |
|---|---|---|---|
| code_gen | 0.925 | 0.974 | 0.957 |
| factual_qa | 0.950 | 0.983 | 1.000 |
| reasoning | 0.933 | 0.983 | 0.983 |

### Oracle tier distribution

| tier | count | share |
|---|---|---|
| turbo | 166 | 0.922 |
| vector | 10 | 0.056 |
| ultra | 4 | 0.022 |

### Oracle tier distribution per task

| task | turbo | vector | ultra |
|---|---|---|---|
| code_gen | 53 (0.88) | 4 (0.07) | 3 (0.05) |
| factual_qa | 57 (0.95) | 2 (0.03) | 1 (0.02) |
| reasoning | 56 (0.93) | 4 (0.07) | 0 (0.00) |

Measured tier load/eviction cost (ms): turbo=3880, vector=11260, ultra=11310


Cost-aware learned router: lambda=0.05 selected on the training split (budget 22628 ms = 1.2x the train-split oracle cost).


### Router comparison (held-out test split)

| policy | avg cost (ms) | quality | oracle-gap captured (%) |
|---|---|---|---|
| random | 37632.6 | 0.971 | 0.0% |
| heuristic | 40886.1 | 0.934 | -150.0% |
| cascade (confidence gate) | 26981.9 | 0.934 | -150.0% |
| cascade (verified gate) | 29390.9 | 0.903 | -275.0% |
| learned | 16890.1 | 0.897 | -300.0% |
| oracle | 18575.2 | 0.995 | 100.0% |
| cascade (verified gate + tier switch) | 30226.8 | 0.903 | -275.0% |
| learned (cost-aware, budgeted) | 18106.9 | 0.897 | -300.0% |

### Cost-aware learned router: quality/cost frontier (sklearn-logreg (n=378))

| cost penalty lambda | avg cost (ms) | quality | tier mix |
|---|---|---|---|
| 0.00 | 41662.2 | 0.971 | turbo:0, vector:36, ultra:18 |
| 0.05 | 18106.9 | 0.897 | turbo:49, vector:5, ultra:0 |
| 0.10 | 17071.7 | 0.897 | turbo:52, vector:2, ultra:0 |
| 0.20 | 16524.4 | 0.897 | turbo:54, vector:0, ultra:0 |
| 0.40 | 16524.4 | 0.897 | turbo:54, vector:0, ultra:0 |
| 0.80 | 16524.4 | 0.897 | turbo:54, vector:0, ultra:0 |
| 1.60 | 16524.4 | 0.897 | turbo:54, vector:0, ultra:0 |

### Router feature ablation (held-out split)

| feature subset | agreement | avg cost (ms) | quality | capture (%) |
|---|---|---|---|---|
| length only | 0.889 | 16524.4 | 0.897 | -140.0% |
| task keywords only | 0.889 | 16524.4 | 0.897 | -140.0% |
| surface ratios only | 0.889 | 16524.4 | 0.897 | -140.0% |
| all features | 0.870 | 16927.9 | 0.897 | -140.0% |