## ChatML + 2048 tokens vs the standard few-shot frame

Both tables use strict scoring on the same prompts; `few→ChatML` is the change. Latency is wall-clock around the HTTP request, CPU-only engine, 4 threads, `-c 2048`, temperature 0.

### Generic: the same 12 random held-out prompts on all three tiers

| tier | n | quality few→ChatML | latency mean few→ChatML (s) | latency median few→ChatML (s) |
|---|---|---|---|---|
| turbo | 12 | 1.000 → 0.917 | 16.9 → 5.6 | 16.4 → 5.5 |
| vector | 12 | 1.000 → 0.806 | 28.2 → 113.1 | 31.5 → 35.3 |
| ultra | 12 | 0.944 → 0.583 | 30.7 → 241.7 | 32.7 → 119.3 |

### Reasoning-specific: ultra's 12 original failures (selected set)

| tier | n | quality few→ChatML | latency mean few→ChatML (s) | latency median few→ChatML (s) |
|---|---|---|---|---|
| ultra (own failures) | 12 | 0.201 → 0.646 | 35.3 → 240.6 | 33.4 → 137.2 |

The two sets differ: only `v2_037_code_gen` appears in both. The reasoning table is a selected set of known failures and is not comparable to the generic sample as an estimate of average behaviour.
