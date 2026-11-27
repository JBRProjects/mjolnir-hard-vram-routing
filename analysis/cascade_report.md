## On-policy vs off-policy cascade (live mode)

Prompts: 54 (matched ids in both files).
Random-routing floor Q=0.718, oracle ceiling Q=0.927 (recomputed from the off-policy scores on these ids).

### Policy comparison

| policy | avg cost (ms) | avg gen (ms) | avg switch (ms) | avg reset (ms) | quality | oracle-gap captured (%) |
|---|---|---|---|---|---|---|
| off-policy cascade (gen only) | 34985.9 | 34985.9 | 0.0 | 0.0 | 0.890 | 82.4% |
| off-policy cascade (+ measured switch) | 38329.6 | 34985.9 | 3343.7 | 0.0 | 0.890 | 82.4% |
| off-policy (normalized to today's hardware, gen only) | 20416.3 | 20416.3 | 0.0 | 0.0 | 0.890 | 82.4% |
| off-policy (normalized to today's hardware, + switch) | 21880.8 | 20416.3 | 1464.5 | 0.0 | 0.890 | 82.4% |
| on-policy cascade (gen only) | 20006.4 | 20006.4 | 0.0 | 0.0 | 0.890 | 82.4% |
| on-policy cascade (+ measured switch) | 21470.9 | 20006.4 | 1464.5 | 0.0 | 0.890 | 82.4% |
| on-policy cascade (+ reset to turbo) | 21997.5 | 20006.4 | 1464.5 | 526.6 | 0.890 | 82.4% |

Recorded load/eviction cost (ms, measured 2026-11-11T22:13:26.8379896-05:00): turbo=3880, vector=11260, ultra=11310.

The cycle-2 oracle and switch costs were measured on a different day: on this run, decode was turbo 0.62x, vector 0.53x, ultra 0.53x and tier loads were vector 0.44x, ultra 0.44x of the recorded values. The two *normalized* rows rescale the off-policy costs by those measured ratios so the remaining difference is about the policy path, not machine drift. Quality is unaffected.

### Escalation behaviour

| quantity | value |
|---|---|
| requests that escalated | 8/54 (14.8%) |
| final tier = turbo | 46 (85.2%) |
| final tier = vector | 0 (0.0%) |
| final tier = ultra | 8 (14.8%) |
| generated on turbo | 54 |
| generated on vector | 8 |
| generated on ultra | 8 |
| verifier accepted at turbo | 46/54 |
| verifier accepted at vector | 0/8 |
| same final tier as off-policy cascade | 54/54 (100.0%) |
| avg setup load (first tier, not charged) | 144.5 ms |

### Per-task comparison

| task | n | off-policy cost (ms) | off-policy Q | on-policy cost (ms) | on-policy Q | escalated |
|---|---|---|---|---|---|---|
| code_gen | 18 | 72596.0 | 0.949 | 39002.2 | 0.949 | 8/18 |
| factual_qa | 18 | 18260.1 | 0.833 | 11307.8 | 0.833 | 0/18 |
| reasoning | 18 | 24132.7 | 0.889 | 14102.8 | 0.889 | 0/18 |
