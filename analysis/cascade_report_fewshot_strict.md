## On-policy vs off-policy cascade (live mode)

Prompts: 54 (matched ids in both files).
Random-routing floor Q=0.971, oracle ceiling Q=0.995 (recomputed from the off-policy scores on these ids).

### Policy comparison

| policy | avg cost (ms) | avg gen (ms) | avg switch (ms) | avg reset (ms) | quality | oracle-gap captured (%) |
|---|---|---|---|---|---|---|
| off-policy cascade (gen only) | 29390.9 | 29390.9 | 0.0 | 0.0 | 0.903 | -275.0% |
| off-policy cascade (+ measured switch) | 30226.8 | 29390.9 | 835.9 | 0.0 | 0.903 | -275.0% |
| off-policy (normalized to today's hardware, gen only) | 22497.9 | 22497.9 | 0.0 | 0.0 | 0.903 | -275.0% |
| off-policy (normalized to today's hardware, + switch) | 22989.0 | 22497.9 | 491.1 | 0.0 | 0.903 | -275.0% |
| on-policy cascade (gen only) | 18074.8 | 18074.8 | 0.0 | 0.0 | 0.903 | -275.0% |
| on-policy cascade (+ measured switch) | 18565.9 | 18074.8 | 491.1 | 0.0 | 0.903 | -275.0% |
| on-policy cascade (+ reset to turbo) | 18699.3 | 18074.8 | 491.1 | 133.4 | 0.903 | -275.0% |

Recorded load/eviction cost (ms, measured 2026-11-11T22:13:26.8379896-05:00): turbo=3880, vector=11260, ultra=11310.

The cycle-2 oracle and switch costs were measured on a different day: on this run, decode was turbo 1.03x, vector 0.37x, ultra 1.01x and tier loads were vector 0.68x, ultra 0.50x of the recorded values. The two *normalized* rows rescale the off-policy costs by those measured ratios so the remaining difference is about the policy path, not machine drift. Quality is unaffected.

### Escalation behaviour

| quantity | value |
|---|---|
| requests that escalated | 2/54 (3.7%) |
| final tier = turbo | 52 (96.3%) |
| final tier = vector | 0 (0.0%) |
| final tier = ultra | 2 (3.7%) |
| generated on turbo | 54 |
| generated on vector | 2 |
| generated on ultra | 2 |
| verifier accepted at turbo | 52/54 |
| verifier accepted at vector | 0/2 |
| same final tier as off-policy cascade | 54/54 (100.0%) |
| avg setup load (first tier, not charged) | 161.7 ms |

### Per-task comparison

| task | n | off-policy cost (ms) | off-policy Q | on-policy cost (ms) | on-policy Q | escalated |
|---|---|---|---|---|---|---|
| code_gen | 18 | 63179.2 | 0.986 | 27880.5 | 0.986 | 2/18 |
| factual_qa | 18 | 8501.2 | 0.889 | 8713.4 | 0.889 | 0/18 |
| reasoning | 18 | 19000.1 | 0.833 | 19103.8 | 0.833 | 0/18 |
