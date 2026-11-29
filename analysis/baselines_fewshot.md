## Missing baselines and uncertainty (held-out 54 prompts)

Recomputed from the committed metric-v2 scores; 10,000 bootstrap resamples, seed 20261127.
Random floor Q=0.878, oracle ceiling Q=0.921.
Rows without a switch suffix are generation-only (tier assumed resident). Rows marked `+ switches` additionally charge the recorded load cost whenever the chosen tier changes between consecutive held-out requests in committed order; the first load is setup and is not charged. Always-X policies never switch, so their generation-only rows are already switch-free.

| policy | quality (95% CI) | avg cost (ms) | oracle-gap captured (%) |
|---|---|---|---|
| random (floor) | 0.878 [0.790, 0.954] | 37814.5 | 0.0% |
| always-turbo | 0.841 [0.741, 0.929] | 16524.4 | -85.7% |
| always-vector | 0.897 [0.812, 0.968] | 42805.7 | 42.9% |
| always-ultra | 0.853 [0.755, 0.940] | 30591.6 | -57.1% |
| static task rule (metadata) | 0.835 [0.735, 0.926] | 29245.1 | -100.0% |
| static task rule (prompt-derived) | 0.835 [0.731, 0.926] | 29245.1 | -100.0% |
| static task rule (+ switches) | 0.835 [0.733, 0.921] | 32548.8 | -100.0% |
| verified cascade (+ recorded switch) | 0.847 [0.750, 0.940] | 30226.8 | -71.4% |
| learned cost-aware (+ switches) | 0.841 [0.741, 0.929] | 34096.1 | -85.7% |
| oracle (ceiling) | 0.921 [0.847, 0.981] | 18415.5 | 100.0% |
| oracle (+ switches) | 0.921 [0.847, 0.981] | 19818.3 | 100.0% |

Paired bootstrap difference (cascade - always-ultra): -0.006 95% CI [-0.093, +0.080] — the interval includes zero, so the quality advantage over always-ultra is not established at n=54.

