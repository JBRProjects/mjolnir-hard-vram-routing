"""Compare the on-policy cascade with the off-policy numbers on the SAME prompts.

Reads the per-request records produced by `harness/run_cascade.py` and the
committed off-policy oracle/scores, and writes a side-by-side table:

  off-policy (gen only / + measured switch)   from router/cascade.py
  on-policy  (gen only / + measured switch / + reset to turbo)   from live records

The floor (random routing) and ceiling (oracle) are recomputed from the
off-policy scores restricted to the overlapping ids, so "oracle-gap captured"
uses the same reference points as analysis/report.py.

Usage:
  python analysis/report_cascade.py --onpolicy harness/cascade_onpolicy.jsonl
      [--scores scoring/scores_v2.jsonl] [--out analysis/cascade_report.md]
      [--json analysis/cascade_results.json]
"""
import argparse, collections, json, pathlib, random, statistics, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from router.cascade import cascade_verified, load_switch_costs  # noqa: E402

TIER_ORDER = ["turbo", "vector", "ultra"]


def load(path):
    return [json.loads(l) for l in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def mean(vals):
    return statistics.mean(vals) if vals else 0.0


def artifact(row, tier):
    e = (row.get("tiers") or {}).get(tier) or {}
    return e.get("code") if "code" in e else (e.get("answer") or "")


def off_policy(score_by_id, ids, switch_ms=None):
    costs, qs, gen, mix = [], [], [], collections.Counter()
    for pid in ids:
        r = score_by_id[pid]
        contents = {t: artifact(r, t) for t in TIER_ORDER}
        lat = {t: (r.get("tiers", {}).get(t) or {}).get("latency_ms", 0) for t in TIER_ORDER}
        task, fn, tests = r.get("task", ""), r.get("fn"), r.get("tests")
        tier, cost = cascade_verified(task, contents, lat, fn, tests, switch_ms)
        # same path with the switch costs zeroed gives the generation-only part
        _, gen_only = cascade_verified(task, contents, lat, fn, tests)
        costs.append(cost)
        gen.append(gen_only)
        qs.append((r.get("tiers", {}).get(tier) or {}).get("quality", 0.0))
        mix[tier] += 1
    return {"cost_ms": mean(costs), "gen_ms": mean(gen),
            "switch_ms": mean(costs) - mean(gen), "quality": mean(qs), "mix": dict(mix)}


def on_policy(records, key):
    return {"cost_ms": mean([float(r[key]) for r in records]),
            "quality": mean([float(r["final_quality"]) for r in records])}


def bounds(score_by_id, ids):
    """Random-routing floor and oracle ceiling on the same ids/order as report.py."""
    random.seed(0)
    floor, ceil = [], []
    for pid in ids:
        r = score_by_id[pid]
        t = TIER_ORDER[int(random.random() * 3) % 3]
        floor.append((r.get("tiers", {}).get(t) or {}).get("quality", 0.0))
        ceil.append(r.get("best_quality", 0.0))
    return mean(floor), mean(ceil)


def capture(q, floor, ceil):
    return 0.0 if ceil <= floor else 100.0 * (q - floor) / (ceil - floor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onpolicy", default=str(BASE / "harness" / "cascade_onpolicy.jsonl"))
    ap.add_argument("--scores", default=str(BASE / "scoring" / "scores_v2.jsonl"))
    ap.add_argument("--switch-cost", default=str(BASE / "harness" / "switch_cost.json"))
    ap.add_argument("--out", default=str(BASE / "analysis" / "cascade_report.md"))
    ap.add_argument("--json", default=str(BASE / "analysis" / "cascade_results.json"))
    args = ap.parse_args()

    for p in (args.onpolicy, args.scores):
        if not pathlib.Path(p).exists():
            print(f"missing input: {p}")
            return 1

    records = load(args.onpolicy)
    score_rows = load(args.scores)
    score_by_id = {r["id"]: r for r in score_rows}
    ids = [r["id"] for r in records if r["id"] in score_by_id]
    missing = len(records) - len(ids)
    if not ids:
        print("no overlapping ids between the on-policy run and the scores file")
        return 1
    switch_ms = load_switch_costs(args.switch_cost)
    floor, ceil = bounds(score_by_id, ids)

    off_plain = off_policy(score_by_id, ids)
    off_switch = off_policy(score_by_id, ids, switch_ms)
    on_plain = on_policy(records, "gen_ms")
    on_switch = on_policy(records, "total_ms")
    on_reset = on_policy(records, "total_with_reset_ms")
    gen_avg = mean([r["gen_ms"] for r in records])
    sw_avg = mean([r["switch_ms"] for r in records])
    reset_avg = mean([r["reset_ms"] for r in records])
    pts = {
        "off-policy cascade (gen only)": dict(off_plain, gen_ms=off_plain["gen_ms"],
                                              switch_ms=0.0, reset_ms=0.0),
        "off-policy cascade (+ measured switch)": dict(off_switch, gen_ms=off_switch["gen_ms"],
                                                      switch_ms=off_switch["switch_ms"], reset_ms=0.0),
        "on-policy cascade (gen only)": dict(on_plain, gen_ms=gen_avg,
                                             switch_ms=0.0, reset_ms=0.0),
        "on-policy cascade (+ measured switch)": dict(on_switch, gen_ms=gen_avg,
                                                      switch_ms=sw_avg, reset_ms=0.0),
        "on-policy cascade (+ reset to turbo)": dict(on_reset, gen_ms=gen_avg,
                                                     switch_ms=sw_avg, reset_ms=reset_avg),
    }

    final_mix = collections.Counter(r["final_tier"] for r in records)
    attempts = collections.Counter(a["tier"] for r in records for a in r["attempts"])
    accepted = collections.Counter(a["tier"] for r in records for a in r["attempts"] if a["accepted"])
    escalated = sum(1 for r in records if len(r["attempts"]) > 1)
    # agreement with the off-policy choice on the same prompts
    off_tiers = {}
    for pid in ids:
        r = score_by_id[pid]
        contents = {t: artifact(r, t) for t in TIER_ORDER}
        lat = {t: (r.get("tiers", {}).get(t) or {}).get("latency_ms", 0) for t in TIER_ORDER}
        off_tiers[pid] = cascade_verified(r.get("task", ""), contents, lat,
                                          r.get("fn"), r.get("tests"))[0]
    agree = sum(1 for r in records if off_tiers.get(r["id"]) == r["final_tier"])

    modes = {r.get("mode") for r in records}
    is_mock = "mock" in modes

    out = []
    A = out.append
    if is_mock:
        A("> **MOCK DATA — pipeline validation only. These are NOT results.**\n")
    A(f"## On-policy vs off-policy cascade ({', '.join(sorted(modes))} mode)\n")
    A(f"Prompts: {len(ids)} (matched ids in both files"
      + (f"; {missing} on-policy ids not in scores" if missing else "") + ").")
    A(f"Random-routing floor Q={floor:.3f}, oracle ceiling Q={ceil:.3f} "
      "(recomputed from the off-policy scores on these ids).\n")
    A("### Policy comparison\n")
    A("| policy | avg cost (ms) | avg gen (ms) | avg switch (ms) | avg reset (ms) | "
      "quality | oracle-gap captured (%) |")
    A("|---|---|---|---|---|---|---|")
    for name, p in pts.items():
        q = p["quality"]
        A(f"| {name} | {p['cost_ms']:.1f} | {p['gen_ms']:.1f} | {p['switch_ms']:.1f} | "
          f"{p['reset_ms']:.1f} | {q:.3f} | {capture(q, floor, ceil):.1f}% |")
    A(f"\nMeasured load/eviction cost (ms): "
      + ", ".join(f"{t}={switch_ms[t]:.0f}" for t in TIER_ORDER if t in switch_ms) + "\n")

    A("### Escalation behaviour\n")
    A("| quantity | value |")
    A("|---|---|")
    A(f"| requests that escalated | {escalated}/{len(records)} ({escalated/max(1,len(records)):.1%}) |")
    for t in TIER_ORDER:
        A(f"| final tier = {t} | {final_mix.get(t,0)} ({final_mix.get(t,0)/max(1,len(records)):.1%}) |")
    for t in TIER_ORDER:
        A(f"| generated on {t} | {attempts.get(t,0)} |")
    for t in ("turbo", "vector"):
        A(f"| verifier accepted at {t} | {accepted.get(t,0)}/{attempts.get(t,0)} |")
    A(f"| same final tier as off-policy cascade | {agree}/{len(records)} "
      f"({agree/max(1,len(records)):.1%}) |")
    A(f"| avg setup load (first tier, not charged) | {mean([r['setup_ms'] for r in records]):.1f} ms |")

    A("\n### Per-task comparison\n")
    A("| task | n | off-policy cost (ms) | off-policy Q | on-policy cost (ms) | "
      "on-policy Q | escalated |")
    A("|---|---|---|---|---|---|---|")
    by_task = collections.defaultdict(list)
    for r in records:
        by_task[r.get("task", "")].append(r)
    for task in sorted(by_task):
        recs = by_task[task]
        task_ids = [r["id"] for r in recs]
        o = off_policy(score_by_id, task_ids, switch_ms)
        n_switch = mean([r["total_ms"] for r in recs])
        n_q = mean([r["final_quality"] for r in recs])
        n_esc = sum(1 for r in recs if len(r["attempts"]) > 1)
        A(f"| {task} | {len(recs)} | {o['cost_ms']:.1f} | {o['quality']:.3f} | "
          f"{n_switch:.1f} | {n_q:.3f} | {n_esc}/{len(recs)} |")

    text = "\n".join(out) + "\n"
    pathlib.Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {args.out}")

    snap = {
        "mode": "mock" if is_mock else "live",
        "prompts": len(ids), "floor": round(floor, 6), "ceiling": round(ceil, 6),
        "policies": {name: {"cost_ms": round(p["cost_ms"], 3),
                            "quality": round(p["quality"], 6),
                            "capture_pct": round(capture(p["quality"], floor, ceil), 3)}
                     for name, p in pts.items()},
        "switch_ms": {t: switch_ms[t] for t in TIER_ORDER if t in switch_ms},
        "behaviour": {"escalated": escalated, "final_mix": dict(final_mix),
                      "attempts": dict(attempts), "verifier_accepted": dict(accepted),
                      "off_policy_agreement": agree,
                      "avg_setup_ms": round(mean([r["setup_ms"] for r in records]), 3)},
    }
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(snap, indent=1, sort_keys=True), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
