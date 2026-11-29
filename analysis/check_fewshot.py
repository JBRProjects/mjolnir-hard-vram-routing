"""Sanity audit of the few-shot re-collection before any number is published.

Checks that the data is complete and clean, then prints per-tier / per-task
quality under BOTH scoring variants and the answer-shape statistics. Exits
non-zero on any integrity failure, so it can run in CI.

  python analysis/check_fewshot.py
  -> analysis/check_fewshot.json

This does not replace verify_results.py: it is the pre-publication check on the
new collection; the committed snapshot check stays on the published data.
"""
import argparse, collections, json, pathlib, re, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "harness"))
from prompt_format import EXAMPLE_QUESTIONS  # noqa: E402
from scoring.score import v2_factual, v2_reasoning, v2_code  # noqa: E402

TIERS = ["turbo", "vector", "ultra"]
TASKS = ["factual_qa", "reasoning", "code_gen"]
_MC_RE = re.compile(r"(?m)^\s*[A-D][.)]\s")
_QS_RE = re.compile(
    r"(?:^|\n)\s*(?:Question|Q|Problem)\s*:|"
    r"\n\s*(?:What|Who|Which|How|Where|When|Why)\b", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", default=str(BASE / "harness" / "oracle_v2_fewshot.jsonl"))
    ap.add_argument("--json", default=str(BASE / "analysis" / "check_fewshot.json"))
    ap.add_argument("--framing", default="fewshot",
                    help="expected framing label in every row")
    ap.add_argument("--tiers", nargs="*", default=TIERS,
                    help="tiers this pass contains (default: all three)")
    ap.add_argument("--partial", action="store_true",
                    help="pass is still running: skip the 180-prompt / split-count assertions")
    args = ap.parse_args()
    tiers = [t for t in args.tiers if t in TIERS]
    rows = []
    for line in pathlib.Path(args.oracle).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # the writer appends whole lines, but a read can race the flush
                if not args.partial:
                    raise
    problems = []
    if not args.partial:
        if len(rows) != 180:
            problems.append(f"expected 180 prompts, got {len(rows)}")
        tasks = collections.Counter(r.get("task") for r in rows)
        splits = collections.Counter(r.get("split") for r in rows)
        if any(tasks[t] != 60 for t in TASKS):
            problems.append(f"task counts != 60: {dict(tasks)}")
        if splits != {"train": 126, "test": 54}:
            problems.append(f"unexpected split counts: {dict(splits)}")
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        problems.append("duplicate prompt ids")

    # Every stored field must still match the eval set it was generated from.
    gold = {r["id"]: r for r in
            (json.loads(l) for l in
             (BASE / "eval_prompts" / "prompts_v2.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip())}
    for r in rows:
        if r.get("framing") != args.framing:
            problems.append(f"{r.get('id')}: framing={r.get('framing')!r} (expected {args.framing!r})")
        g = gold.get(r.get("id"))
        if g is None:
            problems.append(f"unknown id {r.get('id')}")
            continue
        for k in ("prompt", "reference", "task", "split", "fn", "tests"):
            if r.get(k) != g.get(k):
                problems.append(f"{r['id']}: {k} drifted from prompts_v2")
        for t in tiers:
            e = (r.get("tiers") or {}).get(t)
            if e is None or e.get("error"):
                problems.append(f"{r.get('id')}/{t}: missing or error {e and e.get('error')}")
                continue
            c = e.get("content", "") or ""
            if not c.strip():
                problems.append(f"{r['id']}/{t}: empty completion")
            lat = e.get("latency_ms", 0)
            if not isinstance(lat, (int, float)) or lat <= 0:
                problems.append(f"{r['id']}/{t}: bad latency {lat!r}")
            for marker in ("<|endoftext|>", "</s>", "<|im_end|>", "<|eot_id|>",
                           "\nHuman:", "\nUser:", "\nQ:", "\nQuestion:", "\nProblem:"):
                if marker in c:
                    problems.append(f"{r['id']}/{t}: stop/turn marker in output: {marker!r}")
    # The worked examples must not be eval items (contamination guard).
    for eq in EXAMPLE_QUESTIONS:
        hits = [r.get("id") for r in rows if eq in (r.get("prompt") or "")]
        if hits:
            problems.append(f"example is an eval item: {eq[:60]!r} -> {hits}")
    if problems:
        print(f"FEW-SHOT AUDIT FAILED ({len(problems)} problems):")
        for p in problems[:40]:
            print("  -", p)
        return 1

    std = collections.defaultdict(list)
    strict = collections.defaultdict(list)
    task_std = collections.defaultdict(lambda: collections.defaultdict(list))
    shape = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        for t in tiers:
            e = r["tiers"][t]
            c = e.get("content", "") or ""
            task = r.get("task", "")
            ref = r.get("reference", "")
            if task == "code_gen":
                q = v2_code(c, ref, r.get("fn"), r.get("tests"))[0]
                sq = q
            else:
                fn = v2_factual if task == "factual_qa" else v2_reasoning
                q, sq = fn(c, ref), fn(c, ref, strict=True)
            std[t].append(q)
            strict[t].append(sq)
            task_std[task][t].append(q)
            s = shape[t]
            s["n"] += 1
            s["chars"] += len(c)
            s["latency"] += float(e.get("latency_ms", 0))
            if _MC_RE.search(c):
                s["multichoice"] += 1
            if _QS_RE.search(c):
                s["invented_question"] += 1
            if abs(q - sq) > 1e-9:
                s["leniency_dependent"] += 1

    print(f"few-shot audit OK: {len(rows)} prompts"
          f"{' (partial pass)' if args.partial else ''}, tiers={','.join(tiers)}, "
          "no errors, no example leakage, fields match prompts_v2")
    print("| model | standard | strict | mean chars | multi-choice % | continuation % | mean latency ms | lenient-only runs |")
    print("|---|---|---|---|---|---|---|---|")
    snap = {"prompts": len(rows), "tiers": tiers, "tier": {}, "task": {}}
    for t in tiers:
        n = shape[t]["n"] or 1
        mean_q, mean_s = sum(std[t]) / n, sum(strict[t]) / n
        mc = 100.0 * shape[t]["multichoice"] / n
        inv = 100.0 * shape[t]["invented_question"] / n
        lat = shape[t]["latency"] / n
        print(f"| {t} | {mean_q:.3f} | {mean_s:.3f} | {shape[t]['chars']/n:.0f} | "
              f"{mc:.1f} | {inv:.1f} | {lat:.0f} | {shape[t]['leniency_dependent']} |")
        snap["tier"][t] = {"standard": round(mean_q, 6), "strict": round(mean_s, 6),
                           "mean_chars": round(shape[t]["chars"] / n, 1),
                           "multichoice_pct": round(mc, 2),
                           "continuation_pct": round(inv, 2),
                           "mean_latency_ms": round(lat, 1),
                           "leniency_dependent_runs": shape[t]["leniency_dependent"]}
    print("\nper-task standard quality")
    hdr = "| task | " + " | ".join(tiers) + " |"
    print(hdr)
    print("|" + "---|" * (len(tiers) + 1))
    for task in TASKS:
        v = task_std[task]
        print(f"| {task} | " + " | ".join(
            f"{sum(v[t])/max(1,len(v[t])):.3f}" for t in tiers) + " |")
        snap["task"][task] = {t: round(sum(v[t]) / max(1, len(v[t])), 6) for t in tiers}
    pathlib.Path(args.json).write_text(json.dumps(snap, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
