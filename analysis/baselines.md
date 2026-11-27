## Missing baselines and uncertainty (held-out 54 prompts)

Recomputed from the committed metric-v2 scores; 10,000 bootstrap resamples, seed 20261127.
Random floor Q=0.718, oracle ceiling Q=0.927.
Rows without a switch suffix are generation-only (tier assumed resident). Rows marked `+ switches` additionally charge the recorded load cost whenever the chosen tier changes between consecutive held-out requests in committed order; the first load is setup and is not charged. Always-X policies never switch, so their generation-only rows are already switch-free.

| policy | quality (95% CI) | avg cost (ms) | oracle-gap captured (%) |
|---|---|---|---|
| random (floor) | 0.718 [0.593, 0.833] | 42016.9 | 0.0% |
| always-turbo | 0.773 [0.662, 0.880] | 20757.0 | 26.5% |
| always-vector | 0.407 [0.278, 0.537] | 51597.5 | -147.8% |
| always-ultra | 0.872 [0.779, 0.954] | 50361.6 | 73.5% |
| static task rule (metadata) | 0.872 [0.779, 0.951] | 41176.0 | 73.5% |
| static task rule (prompt-derived) | 0.872 [0.779, 0.951] | 41176.0 | 73.5% |
| static task rule (+ switches) | 0.872 [0.781, 0.951] | 44479.7 | 73.5% |
| verified cascade (+ recorded switch) | 0.890 [0.807, 0.963] | 38329.6 | 82.4% |
| learned cost-aware (+ switches) | 0.890 [0.804, 0.963] | 33721.4 | 82.4% |
| oracle (ceiling) | 0.927 [0.853, 0.983] | 25737.3 | 100.0% |
| oracle (+ switches) | 0.927 [0.858, 0.981] | 27987.7 | 100.0% |

Paired bootstrap difference (cascade - always-ultra): +0.019 95% CI [-0.056, +0.093] — the interval includes zero, so the quality advantage over always-ultra is not established at n=54.

