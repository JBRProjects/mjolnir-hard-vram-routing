## Prompt framing audit: raw vs few-shot

Both columns are scored with the same metric functions; only the prompt sent to the tier changes. `strict` drops the lenient fallbacks.

| collection | tier | standard Q | strict Q | mean chars | multi-choice % | invented question % |
|---|---|---|---|---|---|---|
| raw (bare prompt) | turbo | 0.786 | 0.592 | 483 | 2.2 | 0.6 |
| raw (bare prompt) | vector | 0.476 | 0.231 | 497 | 0.0 | 6.1 |
| raw (bare prompt) | ultra | 0.900 | 0.550 | 394 | 5.6 | 17.2 |
| few-shot frame | turbo | 0.899 | 0.899 | 74 | 0.0 | 0.0 |
| few-shot frame | vector | 0.941 | 0.941 | 108 | 0.0 | 0.0 |
| few-shot frame | ultra | 0.880 | 0.863 | 125 | 0.0 | 0.0 |

### Per-task standard quality

| collection | task | turbo | vector | ultra |
|---|---|---|---|---|
| raw | factual_qa | 0.917 | 0.733 | 0.917 |
| raw | reasoning | 0.783 | 0.550 | 0.817 |
| raw | code_gen | 0.659 | 0.143 | 0.968 |
| few-shot | factual_qa | 0.867 | 0.883 | 0.883 |
| few-shot | reasoning | 0.917 | 0.967 | 0.833 |
| few-shot | code_gen | 0.912 | 0.974 | 0.924 |
