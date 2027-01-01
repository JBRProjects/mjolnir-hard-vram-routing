## Prompt framing audit: raw vs few-shot

Both columns are scored with the same metric functions; only the prompt sent to the tier changes. `strict` drops the lenient fallbacks.

| collection | tier | standard Q | strict Q | mean chars | multi-choice % | invented question % |
|---|---|---|---|---|---|---|
| raw (bare prompt) | turbo | 0.820 | 0.620 | 483 | 2.2 | 0.6 |
| raw (bare prompt) | vector | 0.503 | 0.248 | 497 | 0.0 | 6.1 |
| raw (bare prompt) | ultra | 0.906 | 0.539 | 394 | 5.6 | 17.2 |
| few-shot frame | turbo | 0.936 | 0.936 | 74 | 0.0 | 0.0 |
| few-shot frame | vector | 0.980 | 0.980 | 108 | 0.0 | 0.0 |
| few-shot frame | ultra | 0.980 | 0.980 | 227 | 0.0 | 0.0 |

### Per-task standard quality

| collection | task | turbo | vector | ultra |
|---|---|---|---|---|
| raw | factual_qa | 0.950 | 0.817 | 0.933 |
| raw | reasoning | 0.850 | 0.550 | 0.817 |
| raw | code_gen | 0.659 | 0.143 | 0.968 |
| few-shot | factual_qa | 0.950 | 0.983 | 1.000 |
| few-shot | reasoning | 0.933 | 0.983 | 0.983 |
| few-shot | code_gen | 0.925 | 0.974 | 0.957 |
