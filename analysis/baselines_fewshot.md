## Missing baselines and uncertainty (held-out 54 prompts)

Recomputed from the committed metric-v2 scores; 10,000 bootstrap resamples, seed 20261127.
Random floor Q=0.971, oracle ceiling Q=0.995.
Rows without a switch suffix are generation-only (tier assumed resident). Rows marked `+ switches` additionally charge the recorded load cost whenever the chosen tier changes between consecutive held-out requests in committed order; the first load is setup and is not charged. Always-X policies never switch, so their generation-only rows are already switch-free.

| policy | quality (95% CI) | avg cost (ms) | oracle-gap captured (%) |
|---|---|---|---|
| random (floor) | 0.971 [0.926, 1.000] | 37632.6 | 0.0% |
| always-turbo | 0.897 [0.810, 0.968] | 16524.4 | -300.0% |
| always-vector | 0.971 [0.923, 1.000] | 42805.7 | 0.0% |
| always-ultra | 0.995 [0.986, 1.000] | 32020.8 | 100.0% |
| static task rule (metadata) | 0.958 [0.903, 1.000] | 30674.2 | -50.0% |
| static task rule (prompt-derived) | 0.958 [0.903, 1.000] | 30674.2 | -50.0% |
| static task rule (+ switches) | 0.958 [0.903, 1.000] | 33977.9 | -50.0% |
| verified cascade (+ recorded switch) | 0.903 [0.815, 0.977] | 30226.8 | -275.0% |
| learned cost-aware (+ switches) | 0.897 [0.813, 0.968] | 18458.8 | -300.0% |
| oracle (ceiling) | 0.995 [0.986, 1.000] | 18575.2 | 100.0% |
| oracle (+ switches) | 0.995 [0.986, 1.000] | 20258.4 | 100.0% |

Paired bootstrap difference (cascade - always-ultra): -0.093 95% CI [-0.185, -0.019] — the interval excludes zero, so the quality difference from always-ultra is established at n=54.

