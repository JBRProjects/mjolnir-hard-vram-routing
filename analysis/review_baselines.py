"""Baselines and uncertainty for the reviewer's major-concern list.

Recomputes, from the committed metric-v2 scores only (no new hardware data):

  * the missing baselines: always-turbo / always-vector / always-ultra and a
    static task-type rule (both from dataset metadata and inferred from the
    prompt text, so the deployable version is visible);
  * the verified cascade on the same held-out prompts;
  * bootstrap 95% CIs on quality and a PAIRED bootstrap CI for the difference
    between the cascade and always-ultra (the headline comparison).

The random floor and oracle ceiling are recomputed exactly as in
analysis/report_cascade.py so capture percentages are comparable.

Usage:
  python analysis/review_baselines.py
  -> analysis/baselines.md, analysis/baselines.json
"""
import json, pathlib, random, statistics as st, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from router import budget_router                             # noqa: E402
from router.budget_router import prompt_type                 # noqa: E402
from router.cascade import cascade_verified, load_switch_costs  # noqa: E402

TIER_ORDER = ["turbo", "vector", "ultra"]
N_BOOT = 10000
SEED = 20261127


def load(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def artifact(row, tier):
    e = (row.get("tiers") or {}).get(tier) or {}
    return e.get("code") if "code" in e else (e.get("answer") or "")


def entry(row, tier):
    return (row.get("tiers") or {}).get(tier) or {}


def mean(vals):
    return st.mean(vals) if vals else 0.0


def bootstrap_ci(vals, rng, paired_with=None):
    n = len(vals)
    draws = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        if paired_with is None:
            draws.append(mean(vals[i] for i in idx))
        else:
            draws.append(mean(vals[i] - paired_with[i] for i in idx))
    draws.sort()
    point = mean(vals) if paired_with is None else mean([a - b for a, b in zip(vals, paired_with)])
    return point, draws[int(0.025 * N_BOOT)], draws[int(0.975 * N_BOOT)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(BASE / "scoring" / "scores_v2.jsonl"))
    ap.add_argument("--out", default=str(BASE / "analysis" / "baselines.md"))
    ap.add_argument("--json", default=str(BASE / "analysis" / "baselines.json"))
    args = ap.parse_args()
    all_rows = load(args.scores)
    rows = [r for r in all_rows if r.get("split") != "train"]
    switch_ms = load_switch_costs(BASE / "harness" / "switch_cost.json")
    rng_floor = random.Random(0)
    floor = mean([entry(r, TIER_ORDER[int(rng_floor.random() * 3) % 3]).get("quality", 0.0) for r in rows])
    ceiling = mean([r.get("best_quality", 0.0) for r in rows])

    def tier_policy(t):
        return lambda r: (t, entry(r, t).get("latency_ms", 0.0), entry(r, t).get("quality", 0.0))

    def metadata_rule(r):
        t = "ultra" if r.get("task") in ("code_gen", "reasoning") else "turbo"
        return t, entry(r, t).get("latency_ms", 0.0), entry(r, t).get("quality", 0.0)

    def prompt_rule(r):
        code, reason, _ = prompt_type(r.get("prompt", ""))
        t = "ultra" if (code or reason) else "turbo"
        return t, entry(r, t).get("latency_ms", 0.0), entry(r, t).get("quality", 0.0)

    def oracle_fn(r):
        t = r.get("oracle", "turbo")
        return t, entry(r, t).get("latency_ms", 0.0), r.get("best_quality", 0.0)

    def cascade(r):
        contents = {t: artifact(r, t) for t in TIER_ORDER}
        lat = {t: entry(r, t).get("latency_ms", 0.0) for t in TIER_ORDER}
        tier, cost = cascade_verified(r.get("task", ""), contents, lat,
                                      r.get("fn"), r.get("tests"), switch_ms)
        return tier, cost, entry(r, tier).get("quality", 0.0)

    # Deterministic cost-aware router, exactly as in analysis/report.py.
    lam, _, _, _, _ = budget_router.select_lambda(all_rows)
    prob, _ = budget_router.fit_pair_model(all_rows)
    lat = budget_router.tier_latency([r for r in all_rows if r.get("split") == "train"] or all_rows)
    unit = min(v for v in lat.values() if v != float("inf")) or 1.0

    def costaware_fn(r):
        t = max(TIER_ORDER, key=lambda t: prob(r.get("prompt", ""), t)
                - lam * (lat.get(t, 0.0) / unit))
        return t, entry(r, t).get("latency_ms", 0.0), entry(r, t).get("quality", 0.0)

    def with_switches(fn):
        """Charge a recorded load/eviction cost whenever the tier changes
        between consecutive held-out requests (committed order). The first
        request's initial load is harness setup and is not charged."""
        prev = [None]
        def wrapped(r):
            t, cost, q = fn(r)
            sw = 0.0 if prev[0] is None or t == prev[0] else switch_ms.get(t, 0.0)
            prev[0] = t
            return t, cost + sw, q
        return wrapped

    policies = {
        "random (floor)": None,
        "always-turbo": tier_policy("turbo"),
        "always-vector": tier_policy("vector"),
        "always-ultra": tier_policy("ultra"),
        "static task rule (metadata)": metadata_rule,
        "static task rule (prompt-derived)": prompt_rule,
        "static task rule (+ switches)": with_switches(prompt_rule),
        "verified cascade (+ recorded switch)": cascade,
        "learned cost-aware (+ switches)": with_switches(costaware_fn),
        "oracle (ceiling)": None,
        "oracle (+ switches)": with_switches(oracle_fn),
    }
    outcomes = {}
    for name, fn in policies.items():
        if fn is None and name.startswith("random"):
            dr = random.Random(0)
            outcomes[name] = []
            for r in rows:
                t = TIER_ORDER[int(dr.random() * 3) % 3]
                outcomes[name].append((t, entry(r, t).get("latency_ms", 0.0),
                                       entry(r, t).get("quality", 0.0)))
        elif fn is None and name.startswith("oracle"):
            outcomes[name] = [(r.get("oracle", "turbo"),
                               entry(r, r.get("oracle", "turbo")).get("latency_ms", 0.0),
                               r.get("best_quality", 0.0)) for r in rows]
        else:
            outcomes[name] = [fn(r) for r in rows]

    rng = random.Random(SEED)
    snap = {"prompts": len(rows), "n_bootstrap": N_BOOT, "seed": SEED,
            "floor": round(floor, 6), "ceiling": round(ceiling, 6), "policies": {}}
    out = ["## Missing baselines and uncertainty (held-out 54 prompts)\n",
           f"Recomputed from the committed metric-v2 scores; {N_BOOT:,} bootstrap resamples, seed {SEED}.",
           f"Random floor Q={floor:.3f}, oracle ceiling Q={ceiling:.3f}.",
           "Rows without a switch suffix are generation-only (tier assumed resident). "
           "Rows marked `+ switches` additionally charge the recorded load cost whenever "
           "the chosen tier changes between consecutive held-out requests in committed "
           "order; the first load is setup and is not charged. Always-X policies never "
           "switch, so their generation-only rows are already switch-free.\n",
           "| policy | quality (95% CI) | avg cost (ms) | oracle-gap captured (%) |",
           "|---|---|---|---|"]
    for name, vals in outcomes.items():
        qs = [v[2] for v in vals]
        cs = [v[1] for v in vals]
        m, lo, hi = bootstrap_ci(qs, rng)
        cap = 0.0 if name.startswith("random") else (100.0 if name.startswith("oracle") else
              100.0 * (m - floor) / (ceiling - floor) if ceiling > floor else 0.0)
        out.append(f"| {name} | {m:.3f} [{lo:.3f}, {hi:.3f}] | {mean(cs):.1f} | {cap:.1f}% |")
        snap["policies"][name] = {"quality": round(m, 6), "ci": [round(lo, 6), round(hi, 6)],
                                  "cost_ms": round(mean(cs), 3), "capture_pct": round(cap, 3)}

    cq = [v[2] for v in outcomes["verified cascade (+ recorded switch)"]]
    uq = [v[2] for v in outcomes["always-ultra"]]
    d_mean, d_lo, d_hi = bootstrap_ci(cq, rng, paired_with=uq)
    verdict = ("the interval includes zero, so the quality advantage over "
               "always-ultra is not established at n=54" if d_lo <= 0 <= d_hi else
               "the interval excludes zero, so the quality difference from "
               "always-ultra is established at n=54")
    out.append(f"\nPaired bootstrap difference (cascade - always-ultra): {d_mean:+.3f} "
               f"95% CI [{d_lo:+.3f}, {d_hi:+.3f}] — {verdict}.\n")
    snap["paired_cascade_minus_ultra"] = {"mean": round(d_mean, 6),
                                          "ci": [round(d_lo, 6), round(d_hi, 6)]}

    text = "\n".join(out) + "\n"
    pathlib.Path(args.out).write_text(text, encoding="utf-8")
    pathlib.Path(args.json).write_text(json.dumps(snap, indent=1, sort_keys=True), encoding="utf-8")
    print(text)
    print(f"wrote {args.out} and {args.json}")


if __name__ == "__main__":
    main()
