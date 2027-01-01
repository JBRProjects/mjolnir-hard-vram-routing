# Eval v3 pilot calibration (`scores_v3pilot.jsonl`, 45 prompts)


A slice is useful for routing only if the cheapest tier <= 0.85, the best tier >= 0.90 and best - cheapest >= 0.05.

| task | turbo | vector | ultra | random floor | oracle | gap best-cheapest | verdict |
|---|---|---|---|---|---|---|---|
| code_gen | 0.714 | 0.799 | 0.810 | 0.774 | 1.000 | +0.096 | saturated - harden before collecting |
| factual_qa | 0.733 | 0.667 | 0.800 | 0.733 | 0.933 | +0.067 | saturated - harden before collecting |
| reasoning | 0.800 | 1.000 | 0.667 | 0.822 | 1.000 | +0.200 | DISCRIMINATING |

Latency (s, mean / median):

- turbo: 15.3 / 16.3
- vector: 48.1 / 36.9
- ultra: 34.2 / 37.2

Verdict: at least one slice is saturated - harden it before collecting the full set.
