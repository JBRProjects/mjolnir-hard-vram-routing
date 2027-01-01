"""Pilot calibration report for eval v3 (issue #3): is the pilot hard enough?

Reads a scores file produced from the pilot prompts and reports, per task:
per-tier quality, the random floor (mean over tiers), the oracle ceiling,
always-X baselines and the cheapest->best tier gap. A slice only earns a full
collection if it discriminates:

  cheapest tier <= 0.85  AND  best tier >= 0.90  AND  best - cheapest >= 0.05

Slices failing that are saturated (as v2 was): harden them before collecting
the full set. The verdicts are printed, not enforced by exit code, so the
report can run on mock data too (labelled MOCK in that case by the caller).

Usage:
  python analysis/pilot_calibration.py --scores scoring/scores_v3_pilot.jsonl \
      [--out analysis/pilot_calibration.md] [--json analysis/pilot_calibration.json]
"""
import argparse, collections, json, pathlib, statistics, sys

BASE = pathlib.Path(__file__).parent.parent
TIER_ORDER = ["turbo", "vector", "ultra"]


def load(path):
    return [json.loads(l) for l in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(BASE / "scoring" / "scores_v3_pilot.jsonl"))
    ap.add_argument("--out", default=str(BASE / "analysis" / "pilot_calibration.md"))
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    if not pathlib.Path(args.scores).exists():
        print(f"no scores file at {args.scores}"); return 1
    rows = load(args.scores)

    def q(r, t):
        return (r["tiers"].get(t) or {}).get("quality", 0.0)

    def lat(r, t):
        return (r["tiers"].get(t) or {}).get("latency_ms", 0) / 1000.0

    tasks = sorted({r["task"] for r in rows})
    out, snap = [], {"prompts": len(rows), "tasks": {}}
    A = out.append
    A(f"# Eval v3 pilot calibration (`{pathlib.Path(args.scores).name}`, {len(rows)} prompts)\n")
    A("\nA slice is useful for routing only if the cheapest tier <= 0.85, the best "
      "tier >= 0.90 and best - cheapest >= 0.05.\n")
    A("| task | " + " | ".join(TIER_ORDER) + " | random floor | oracle | gap best-cheapest | verdict |")
    A("|---|" + "---|" * 7)
    overall_ok = True
    for task in tasks:
        sub = [r for r in rows if r["task"] == task]
        per = {t: statistics.mean([q(r, t) for r in sub]) for t in TIER_ORDER}
        floor = statistics.mean([statistics.mean([q(r, t) for t in TIER_ORDER]) for r in sub])
        ceil = statistics.mean([q(r, r["oracle"]) for r in sub])
        cheap = per["turbo"]
        best = max(per.values())
        ok = cheap <= 0.85 and best >= 0.90 and (best - cheap) >= 0.05
        overall_ok = overall_ok and ok
        A(f"| {task} | " + " | ".join(f"{per[t]:.3f}" for t in TIER_ORDER)
          + f" | {floor:.3f} | {ceil:.3f} | {best-cheap:+.3f} | "
          + ("DISCRIMINATING" if ok else "saturated - harden before collecting") + " |")
        snap["tasks"][task] = {"per_tier": {t: round(per[t], 4) for t in TIER_ORDER},
                               "floor": round(floor, 4), "oracle": round(ceil, 4),
                               "gap_best_cheapest": round(best - cheap, 4),
                               "discriminating": ok}
    A("\nLatency (s, mean / median):\n")
    for t in TIER_ORDER:
        vals = [lat(r, t) for r in rows if (r["tiers"].get(t) or {}).get("latency_ms")]
        if vals:
            A(f"- {t}: {statistics.mean(vals):.1f} / {statistics.median(vals):.1f}")
            snap.setdefault("latency_s", {})[t] = {"mean": round(statistics.mean(vals), 3),
                                                    "median": round(statistics.median(vals), 3)}
    A(f"\nVerdict: {'all slices discriminate - proceed to full v3 collection' if overall_ok else 'at least one slice is saturated - harden it before collecting the full set'}.\n")
    text = "\n".join(out)
    pathlib.Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(snap, indent=1, sort_keys=True), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
