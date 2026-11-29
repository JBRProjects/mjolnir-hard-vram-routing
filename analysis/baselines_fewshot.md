## Missing baselines and uncertainty (held-out 54 prompts)

Recomputed from the committed metric-v2 scores; 10,000 bootstrap resamples, seed 20261127.
Random floor Q=0.952, oracle ceiling Q=0.995.
Rows without a switch suffix are generation-only (tier assumed resident). Rows marked `+ switches` additionally charge the recorded load cost whenever the chosen tier changes between consecutive held-out requests in committed order; the first load is setup and is not charged. Always-X policies never switch, so their generation-only rows are already switch-free.

| policy | quality (95% CI) | avg cost (ms) | oracle-gap captured (%) |
|---|---|---|---|
| random (floor) | 0.952 [0.895, 0.995] | 37814.5 | 0.0% |
| always-turbo | 0.897 [0.810, 0.968] | 16524.4 | -128.6% |
| always-vector | 0.971 [0.923, 1.000] | 42805.7 | 42.9% |
| always-ultra | 0.965 [0.915, 1.000] | 32490.2 | 28.6% |
| static task rule (metadata) | 0.927 [0.855, 0.983] | 31143.6 | -57.1% |
| static task rule (prompt-derived) | 0.927 [0.855, 0.983] | 31143.6 | -57.1% |
| static task rule (+ switches) | 0.927 [0.858, 0.983] | 34447.3 | -57.1% |
| verified cascade (+ recorded switch) | 0.903 [0.815, 0.977] | 30226.8 | -114.3% |
| learned cost-aware (+ switches) | 0.897 [0.813, 0.968] | 18458.8 | -128.6% |
| oracle (ceiling) | 0.995 [0.986, 1.000] | 18575.2 | 100.0% |
| oracle (+ switches) | 0.995 [0.986, 1.000] | 20258.4 | 100.0% |

Paired bootstrap difference (cascade - always-ultra): -0.062 95% CI [-0.154, +0.025] — the interval includes zero, so the quality advantage over always-ultra is not established at n=54.

