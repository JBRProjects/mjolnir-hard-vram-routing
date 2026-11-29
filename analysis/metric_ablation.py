"""Re-score the COMMITTED raw completions under metric-v2 ablations.

No hardware and no new generation: the only input is harness/oracle_v2.jsonl.
Four variants are computed by toggling two switches in scoring/score.py:

  strict   : drop the lenient answer-matching fallbacks (opening sentences,
             numeric token anywhere, gold-in-text containment)
  repair   : allow repair_code to recover a truncated/prefixed function

The standard variant must reproduce the committed scoring/scores_v2.jsonl
exactly; CI checks that. The ablation answers the reviewer's questions about
how much of ultra's 0.968 code score and the lenient QA matching depend on
post-hoc metric choices.

Usage: python analysis/metric_ablation.py
   -> analysis/metric_ablation.md, analysis/metric_ablation.json
   python analysis/metric_ablation.py --oracle harness/oracle_v2_fewshot.jsonl \
       --scores scoring/scores_v2_fewshot.jsonl \
       --out analysis/metric_ablation_fewshot.md \
       --json analysis/metric_ablation_fewshot.json
"""
import argparse, collections, json, pathlib, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from scoring.score import v2_code, v2_factual, v2_reasoning  # noqa: E402

TIERS = ["turbo", "vector", "ultra"]
TASKS = ["code_gen", "factual_qa", "reasoning"]
VARIANTS = [
    ("v2 (standard)", False, True),
    ("v2 strict", True, True),
    ("v2 no-repair", False, False),
    ("v2 strict + no-repair", True, False),
]


def load(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def mean(v):
    return sum(v) / len(v) if v else 0.0


def _rel(p):
    try:
        return p.resolve().relative_to(BASE).as_posix()
    except ValueError:
        return p.as_posix()


def score_row(row, tier_entry, strict, repair):
    if tier_entry.get("error"):
        return 0.0
    content = tier_entry.get("content", "")
    task = row.get("task", "")
    if task == "code_gen":
        q, _ = v2_code(content, row.get("reference", ""), row.get("fn"),
                       row.get("tests"), repair=repair)
        return q
    if task == "factual_qa":
        return v2_factual(content, row.get("reference", ""), strict=strict)
    return v2_reasoning(content, row.get("reference", ""), strict=strict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", default=str(BASE / "harness" / "oracle_v2.jsonl"))
    ap.add_argument("--scores", default=str(BASE / "scoring" / "scores_v2.jsonl"))
    ap.add_argument("--out", default=str(BASE / "analysis" / "metric_ablation.md"))
    ap.add_argument("--json", default=str(BASE / "analysis" / "metric_ablation.json"))
    args = ap.parse_args()
    oracle_p = pathlib.Path(args.oracle)
    scores_p = pathlib.Path(args.scores)
    oracle = load(oracle_p)
    committed = {r["id"]: r for r in load(scores_p)}
    results = {}
    for name, strict, repair in VARIANTS:
        per_tier = collections.defaultdict(list)
        per_task = collections.defaultdict(lambda: collections.defaultdict(list))
        changed = collections.Counter()
        all_runs = []
        for row in oracle:
            for tier in TIERS:
                e = (row.get("tiers") or {}).get(tier) or {}
                q = score_row(row, e, strict, repair)
                per_tier[tier].append(q)
                per_task[row.get("task", "")][tier].append(q)
                all_runs.append((row["id"], tier, row.get("task", ""), q))
        results[name] = {
            "tier": {t: mean(per_tier[t]) for t in TIERS},
            "task": {task: {t: mean(per_task[task][t]) for t in TIERS} for task in TASKS},
            "runs": all_runs,
        }

    standard = results["v2 (standard)"]["runs"]
    for name, _, _ in VARIANTS[1:]:
        runs = results[name]["runs"]
        n = sum(1 for a, b in zip(standard, runs) if abs(a[3] - b[3]) > 1e-9)
        results[name]["changed_runs"] = n
        results[name]["changed_by_tier"] = dict(collections.Counter(
            a[1] for a, b in zip(standard, runs) if abs(a[3] - b[3]) > 1e-9))
        results[name]["changed_by_task"] = dict(collections.Counter(
            a[2] for a, b in zip(standard, runs) if abs(a[3] - b[3]) > 1e-9))

    # integrity: the standard variant must match the committed scorer exactly
    drift = 0
    for pid, tier, _, q in standard:
        cq = (committed.get(pid, {}).get("tiers", {}).get(tier) or {}).get("quality")
        if cq is None or abs(cq - q) > 1e-9:
            drift += 1

    out = ["## Metric-v2 ablations on the committed oracle (no new generation)\n",
           f"Input: `{_rel(oracle_p)}` ({len(oracle)} prompts x 3 tiers). "
           f"Standard-variant drift against `{_rel(scores_p)}`: **{drift}** tier-runs.\n",
           "| variant | turbo | vector | ultra | changed tier-runs vs standard |",
           "|---|---|---|---|---|"]
    snap = {"prompts": len(oracle), "standard_drift": drift, "variants": {}}
    for name, _, _ in VARIANTS:
        r = results[name]
        changed = r.get("changed_runs", 0)
        out.append(f"| {name} | {r['tier']['turbo']:.3f} | {r['tier']['vector']:.3f} | "
                   f"{r['tier']['ultra']:.3f} | {changed} |")
        snap["variants"][name] = {
            "tier": {t: round(v, 6) for t, v in r["tier"].items()},
            "task": {task: {t: round(v, 6) for t, v in ts.items()} for task, ts in r["task"].items()},
            "changed_runs": changed,
            "changed_by_tier": r.get("changed_by_tier", {}),
            "changed_by_task": r.get("changed_by_task", {}),
        }
    out.append("\n### Per-task detail\n")
    out.append("| variant | task | turbo | vector | ultra |")
    out.append("|---|---|---|---|---|")
    for name, _, _ in VARIANTS:
        for task in TASKS:
            ts = results[name]["task"][task]
            out.append(f"| {name} | {task} | {ts['turbo']:.3f} | {ts['vector']:.3f} | {ts['ultra']:.3f} |")
    text = "\n".join(out) + "\n"
    pathlib.Path(args.out).write_text(text, encoding="utf-8")
    pathlib.Path(args.json).write_text(
        json.dumps(snap, indent=1, sort_keys=True), encoding="utf-8")
    print(text)
    print(f"wrote {args.out} and {args.json} "
          f"(standard drift={drift})")
    return 1 if drift else 0


if __name__ == "__main__":
    sys.exit(main())
