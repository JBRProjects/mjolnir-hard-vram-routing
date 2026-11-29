| policy | avg cost (ms) | quality | oracle-gap captured (%) |
|---|---|---|---|
| random | 42016.9 | 0.755 | 0.0% |
| heuristic | 41675.5 | 0.463 | -139.0% |
| cascade | 20757.0 | 0.792 | 17.6% |
| cascade-verified | 34985.9 | 0.909 | 73.5% |
| learned | 21466.6 | 0.810 | 26.5% |
| oracle | 26107.5 | 0.965 | 100.0% |
| cascade-verified+switch | 38329.6 | 0.909 | 73.5% |
| learned-cost-aware | 30699.0 | 0.909 | 73.5% |

## Per-task quality on the test split

| task | turbo | vector | ultra |
|---|---|---|---|
| code_gen | 0.597 | 0.056 | 0.949 |
| factual_qa | 0.889 | 0.833 | 0.889 |
| reasoning | 0.889 | 0.500 | 0.833 |

## Oracle tier distribution (test split)

| tier | count | share |
|---|---|---|
| turbo | 44 | 0.815 |
| vector | 1 | 0.019 |
| ultra | 9 | 0.167 |

## Cost-aware learned router: quality/cost frontier

| cost penalty lambda | avg cost (ms) | quality | tier mix |
|---|---|---|---|
| 0.00 | 50361.6 | 0.890 | turbo:0, vector:0, ultra:54 |
| 0.05 | 35868.3 | 0.909 | turbo:27, vector:0, ultra:27 |
| 0.10 | 30699.0 | 0.909 | turbo:36, vector:0, ultra:18 |
| 0.20 | 23542.2 | 0.792 | turbo:49, vector:0, ultra:5 |
| 0.40 | 20757.0 | 0.792 | turbo:54, vector:0, ultra:0 |
| 0.80 | 20757.0 | 0.792 | turbo:54, vector:0, ultra:0 |
| 1.60 | 20757.0 | 0.792 | turbo:54, vector:0, ultra:0 |
