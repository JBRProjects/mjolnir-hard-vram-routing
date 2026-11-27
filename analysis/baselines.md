## Missing baselines and uncertainty (held-out 54 prompts)

Recomputed from the committed metric-v2 scores; 10,000 bootstrap resamples, seed 20261127.
Random floor Q=0.718, oracle ceiling Q=0.927.

| policy | quality (95% CI) | avg cost (ms) | oracle-gap captured (%) |
|---|---|---|---|
| random (floor) | 0.718 [0.593, 0.833] | 42016.9 | 0.0% |
| always-turbo | 0.773 [0.662, 0.880] | 20757.0 | 26.5% |
| always-vector | 0.407 [0.278, 0.537] | 51597.5 | -147.8% |
| always-ultra | 0.872 [0.779, 0.954] | 50361.6 | 73.5% |
| static task rule (metadata) | 0.872 [0.779, 0.951] | 41176.0 | 73.5% |
| static task rule (prompt-derived) | 0.872 [0.779, 0.951] | 41176.0 | 73.5% |
| verified cascade (+ recorded switch) | 0.890 [0.806, 0.963] | 38329.6 | 82.4% |
| oracle (ceiling) | 0.927 [0.858, 0.981] | 25737.3 | 100.0% |

Paired bootstrap difference (cascade - always-ultra): +0.019 95% CI [-0.056, +0.093] — the interval includes zero, so the quality advantage over always-ultra is not established at n=54.

