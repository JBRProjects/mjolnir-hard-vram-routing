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


def off_policy(score_by_id, ids, switch_ms=None, latency_scale=None, switch_scale=None):
    """Off-policy cascade, optionally rescaled to current machine conditions.

    `latency_scale[t]` / `switch_scale[t]` are measured on-policy-to-recorded
    ratios, used only for the normalized comparison rows (cycle-2 data was
    collected on a different day and both decode and load times changed).
    """
    latency_scale, switch_scale = latency_scale or {}, switch_scale or {}
    costs, qs, gen, mix = [], [], [], collections.Counter()
    for pid in ids:
        r = score_by_id[pid]
        contents = {t: artifact(r, t) for t in TIER_ORDER}
        lat = {t: (r.get("tiers", {}).get(t) or {}).get("latency_ms", 0) * latency_scale.get(t, 1.0)
               for t in TIER_ORDER}
        sw = {t: v * switch_scale.get(t, 1.0) for t, v in (switch_ms or {}).items()}
        task, fn, tests = r.get("task", ""), r.get("fn"), r.get("tests")
        tier, cost = cascade_verified(task, contents, lat, fn, tests, sw)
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
    ap.add_argument("--oracle", default=str(BASE / "harness" / "oracle_v2.jsonl"),
                    help="cycle-2 oracle, used only to rescale off-policy costs to current hardware")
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

    # The cycle-2 oracle was collected on a different day; decode and load times
    # on this machine have changed. Measure the drift from the same prompts and
    # add normalized off-policy rows so the comparison is about the policy path,
    # not about how fast the machine is today.
    oracle_by_id = {}
    if pathlib.Path(args.oracle).exists():
        oracle_by_id = {r["id"]: r for r in load(args.oracle)}
    lat_scale, switch_scale = {}, {}
    for t in TIER_ORDER:
        ratios = []
        for r in records:
            a = next((a for a in r["attempts"] if a["tier"] == t and not a.get("error")), None)
            o = (oracle_by_id.get(r["id"], {}).get("tiers") or {}).get(t) or {}
            if a and o.get("latency_ms"):
                ratios.append(a["latency_ms"] / o["latency_ms"])
        if ratios:
            lat_scale[t] = mean(ratios)
        loads = [a["load_ms"] for r in records for a in r["attempts"]
                 if a["tier"] == t and a["load_ms"] > 0 and not a.get("error")]
        if loads and switch_ms.get(t):
            switch_scale[t] = mean(loads) / switch_ms[t]

    off_plain = off_policy(score_by_id, ids)
    off_switch = off_policy(score_by_id, ids, switch_ms)
    off_norm_gen = off_policy(score_by_id, ids, latency_scale=lat_scale)
    off_norm_switch = off_policy(score_by_id, ids, switch_ms, lat_scale, switch_scale)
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
        "off-policy (normalized to today's hardware, gen only)": dict(
            off_norm_gen, gen_ms=off_norm_gen["gen_ms"], switch_ms=0.0, reset_ms=0.0),
        "off-policy (normalized to today's hardware, + switch)": dict(
            off_norm_switch, gen_ms=off_norm_switch["gen_ms"],
            switch_ms=off_norm_switch["switch_ms"], reset_ms=0.0),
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
    A(f"\nRecorded load/eviction cost (ms, measured {json.loads(pathlib.Path(args.switch_cost).read_text(encoding='utf-8-sig')).get('measured_at', 'earlier')}): "
      + ", ".join(f"{t}={switch_ms[t]:.0f}" for t in TIER_ORDER if t in switch_ms) + ".")
    if lat_scale or switch_scale:
        A("\nThe cycle-2 oracle and switch costs were measured on a different day: "
          "on this run, decode was "
          + ", ".join(f"{t} {lat_scale[t]:.2f}x" for t in TIER_ORDER if t in lat_scale)
          + " and tier loads were "
          + ", ".join(f"{t} {switch_scale[t]:.2f}x" for t in TIER_ORDER if t in switch_scale)
          + " of the recorded values. The two *normalized* rows rescale the off-policy "
            "costs by those measured ratios so the remaining difference is about the "
            "policy path, not machine drift. Quality is unaffected.\n")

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
        "normalization": {"latency_scale": {t: round(v, 6) for t, v in lat_scale.items()},
                          "switch_scale": {t: round(v, 6) for t, v in switch_scale.items()}},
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
