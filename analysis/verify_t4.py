"""Check the published T4 numbers (RESULTS 2.8) against the committed scores.

Recomputes per-task quality, overall quality and the held-out baselines from
`scoring/scores_t4.jsonl` and compares them with the values printed in
RESULTS.md section 2.8 / PAPER.md section 5.4. Exit 0 = in sync.

Usage: python analysis/verify_t4.py
"""
import json, pathlib, statistics, sys

BASE = pathlib.Path(__file__).parent.parent
SCORES = BASE / "scoring" / "scores_t4.jsonl"
TIERS = ["turbo", "vector", "ultra"]

# published values (RESULTS 2.8), rounded as printed there
EXPECTED_PER_TASK = {
    "factual_qa": {"turbo": 1.000, "vector": 1.000, "ultra": 0.967},
    "reasoning": {"turbo": 0.950, "vector": 0.983, "ultra": 0.983},
    "code_gen": {"turbo": 0.967, "vector": 0.956, "ultra": 0.935},
}
EXPECTED_OVERALL = {"turbo": 0.972, "vector": 0.980, "ultra": 0.962}
EXPECTED_TEST = {  # (quality, avg cost s)
    "random": (0.964, 10.5),
    "always-turbo": (0.963, 0.7),
    "always-vector": (0.977, 17.6),
    "always-ultra": (0.952, 13.1),
    "oracle": (1.000, 1.5),
}
TOL_Q, TOL_C = 0.002, 0.15


def main():
    if not SCORES.exists():
        print(f"missing {SCORES}")
        return 1
    rows = [json.loads(l) for l in SCORES.read_text(encoding="utf-8").splitlines() if l.strip()]
    test = [r for r in rows if r.get("split") != "train"]
    problems = []

    def q(r, t):
        return (r["tiers"].get(t) or {}).get("quality", 0.0)

    def c(r, t):
        return (r["tiers"].get(t) or {}).get("latency_ms", 0) / 1000.0

    for task, exp in EXPECTED_PER_TASK.items():
        got = {t: statistics.mean([q(r, t) for r in rows if r["task"] == task]) for t in TIERS}
        for t, v in exp.items():
            if abs(got[t] - v) > TOL_Q:
                problems.append(f"per-task {task}/{t}: {got[t]:.3f} != {v:.3f}")
    for t, v in EXPECTED_OVERALL.items():
        got = statistics.mean([q(r, t) for r in rows])
        if abs(got - v) > TOL_Q:
            problems.append(f"overall {t}: {got:.3f} != {v:.3f}")

    def held_out(chooser):
        qq = statistics.mean([q(r, chooser(r)) for r in test])
        cc = statistics.mean([c(r, chooser(r)) for r in test])
        return qq, cc

    got_test = {
        "random": (statistics.mean([statistics.mean([q(r, t) for t in TIERS]) for r in test]),
                   statistics.mean([statistics.mean([c(r, t) for t in TIERS]) for r in test])),
        "always-turbo": held_out(lambda r: "turbo"),
        "always-vector": held_out(lambda r: "vector"),
        "always-ultra": held_out(lambda r: "ultra"),
        "oracle": held_out(lambda r: r["oracle"]),
    }
    for name, (eq, ec) in EXPECTED_TEST.items():
        gq, gc = got_test[name]
        if abs(gq - eq) > TOL_Q:
            problems.append(f"test {name} quality: {gq:.3f} != {eq:.3f}")
        if abs(gc - ec) > TOL_C:
            problems.append(f"test {name} cost: {gc:.1f}s != {ec:.1f}s")

    turbo_fails = sum(1 for r in test if q(r, "turbo") < 0.5)
    if turbo_fails != 2:
        problems.append(f"turbo test failures: {turbo_fails} != 2")

    if problems:
        print("T4 NUMBERS DRIFT:")
        for p in problems:
            print("  -", p)
        return 1
    print(f"T4 numbers in sync ({len(rows)} prompts, {len(test)} held out, "
          f"turbo fails {turbo_fails}/54 test rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
