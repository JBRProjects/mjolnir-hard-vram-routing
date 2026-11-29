## Missing baselines and uncertainty (held-out 54 prompts)

Recomputed from the committed metric-v2 scores; 10,000 bootstrap resamples, seed 20261127.
Random floor Q=0.755, oracle ceiling Q=0.965.
Rows without a switch suffix are generation-only (tier assumed resident). Rows marked `+ switches` additionally charge the recorded load cost whenever the chosen tier changes between consecutive held-out requests in committed order; the first load is setup and is not charged. Always-X policies never switch, so their generation-only rows are already switch-free.

| policy | quality (95% CI) | avg cost (ms) | oracle-gap captured (%) |
|---|---|---|---|
| random (floor) | 0.755 [0.639, 0.866] | 42016.9 | 0.0% |
| always-turbo | 0.792 [0.681, 0.889] | 20757.0 | 17.6% |
| always-vector | 0.463 [0.333, 0.593] | 51597.5 | -139.0% |
| always-ultra | 0.890 [0.806, 0.963] | 50361.6 | 64.7% |
| static task rule (metadata) | 0.890 [0.804, 0.963] | 41176.0 | 64.7% |
| static task rule (prompt-derived) | 0.890 [0.802, 0.963] | 41176.0 | 64.7% |
| static task rule (+ switches) | 0.890 [0.804, 0.963] | 44479.7 | 64.7% |
| verified cascade (+ recorded switch) | 0.909 [0.830, 0.977] | 38329.6 | 73.5% |
| learned cost-aware (+ switches) | 0.909 [0.830, 0.977] | 33721.4 | 73.5% |
| oracle (ceiling) | 0.965 [0.914, 1.000] | 26107.5 | 100.0% |
| oracle (+ switches) | 0.965 [0.915, 1.000] | 28638.2 | 100.0% |

Paired bootstrap difference (cascade - always-ultra): +0.019 95% CI [-0.074, +0.111] — the interval includes zero, so the quality advantage over always-ultra is not established at n=54.

