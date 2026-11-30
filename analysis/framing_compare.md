## Prompt framing audit: raw vs few-shot

Both columns are scored with the same metric functions; only the prompt sent to the tier changes. `strict` drops the lenient fallbacks.

| collection | tier | standard Q | strict Q | mean chars | multi-choice % | invented question % |
|---|---|---|---|---|---|---|
| raw (bare prompt) | turbo | 0.798 | 0.592 | 483 | 2.2 | 0.6 |
| raw (bare prompt) | vector | 0.503 | 0.248 | 497 | 0.0 | 6.1 |
| raw (bare prompt) | ultra | 0.906 | 0.550 | 394 | 5.6 | 17.2 |
| few-shot frame | turbo | 0.931 | 0.931 | 74 | 0.0 | 0.0 |
| few-shot frame | vector | 0.975 | 0.975 | 108 | 0.0 | 0.0 |
| few-shot frame | ultra | 0.991 | 0.991 | 227 | 0.0 | 0.0 |

### Per-task standard quality

| collection | task | turbo | vector | ultra |
|---|---|---|---|---|
| raw | factual_qa | 0.950 | 0.817 | 0.933 |
| raw | reasoning | 0.783 | 0.550 | 0.817 |
| raw | code_gen | 0.659 | 0.143 | 0.968 |
| few-shot | factual_qa | 0.950 | 0.983 | 1.000 |
| few-shot | reasoning | 0.917 | 0.967 | 0.983 |
| few-shot | code_gen | 0.925 | 0.974 | 0.990 |
