## Report: `oracle_v2.jsonl` / `scores_v2.jsonl`

Prompts: 180 (test split: 54)


### Tier characterization

| tier | runs | errors | avg latency (s) | median (s) | p90 (s) | avg tok/s |
|---|---|---|---|---|---|---|
| turbo | 180 | 0 | 20.3 | 19.7 | 25.3 | 6.54 |
| vector | 180 | 0 | 49.6 | 48.2 | 60.3 | 2.67 |
| ultra | 180 | 0 | 49.9 | 48.6 | 57.2 | 2.59 |

### Per-task quality (all prompts)

| task | turbo | vector | ultra |
|---|---|---|---|
| code_gen | 0.659 | 0.143 | 0.968 |
| factual_qa | 0.950 | 0.817 | 0.933 |
| reasoning | 0.850 | 0.550 | 0.817 |

### Oracle tier distribution

| tier | count | share |
|---|---|---|
| turbo | 148 | 0.822 |
| vector | 6 | 0.033 |
| ultra | 26 | 0.144 |

### Oracle tier distribution per task

| task | turbo | vector | ultra |
|---|---|---|---|
| code_gen | 37 (0.62) | 3 (0.05) | 20 (0.33) |
| factual_qa | 57 (0.95) | 2 (0.03) | 1 (0.02) |
| reasoning | 54 (0.90) | 1 (0.02) | 5 (0.08) |

Measured tier load/eviction cost (ms): turbo=3880, vector=11260, ultra=11310


Cost-aware learned router: lambda=0.05 selected on the training split (budget 30424 ms = 1.2x the train-split oracle cost).


### Router comparison (held-out test split)

| policy | avg cost (ms) | quality | oracle-gap captured (%) |
|---|---|---|---|
| random | 42016.9 | 0.755 | 0.0% |
| heuristic | 41675.5 | 0.463 | -139.0% |
| cascade (confidence gate) | 20757.0 | 0.792 | 17.6% |
| cascade (verified gate) | 34985.9 | 0.909 | 73.5% |
| learned | 21466.6 | 0.810 | 26.5% |
| oracle | 26107.5 | 0.965 | 100.0% |
| cascade (verified gate + tier switch) | 38329.6 | 0.909 | 73.5% |
| learned (cost-aware, budgeted) | 30699.0 | 0.909 | 73.5% |

### Cost-aware learned router: quality/cost frontier (sklearn-logreg (n=378))

| cost penalty lambda | avg cost (ms) | quality | tier mix |
|---|---|---|---|
| 0.00 | 39884.5 | 0.909 | turbo:18, vector:0, ultra:36 |
| 0.05 | 30699.0 | 0.909 | turbo:36, vector:0, ultra:18 |
| 0.10 | 30699.0 | 0.909 | turbo:36, vector:0, ultra:18 |
| 0.20 | 22549.3 | 0.792 | turbo:51, vector:0, ultra:3 |
| 0.40 | 20757.0 | 0.792 | turbo:54, vector:0, ultra:0 |
| 0.80 | 20757.0 | 0.792 | turbo:54, vector:0, ultra:0 |
| 1.60 | 20757.0 | 0.792 | turbo:54, vector:0, ultra:0 |

### Router feature ablation (held-out split)

| feature subset | agreement | avg cost (ms) | quality | capture (%) |
|---|---|---|---|---|
| length only | 0.833 | 21466.6 | 0.810 | 38.1% |
| task keywords only | 0.815 | 20757.0 | 0.792 | 30.7% |
| surface ratios only | 0.815 | 20757.0 | 0.792 | 30.7% |
| all features | 0.815 | 20757.0 | 0.792 | 30.7% |