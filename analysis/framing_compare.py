"""Compare the legacy raw-prompt oracle with the few-shot framed re-collection.

This is a measurement audit, not a new scoring metric: it re-scores both oracle
files with the SAME functions in scoring/score.py (standard and strict) and
reports how often each framing makes the tiers produce a usable answer shape.

  python analysis/framing_compare.py
  -> analysis/framing_compare.md, analysis/framing_compare.json

Paths can be overridden with --raw / --framed to compare other collections.
"""
import argparse, collections, json, pathlib, re, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from scoring.score import v2_factual, v2_reasoning, v2_code  # noqa: E402

TIERS = ["turbo", "vector", "ultra"]
TASKS = ["factual_qa", "reasoning", "code_gen"]
_MC_RE = re.compile(r"(?m)^\s*[A-D][.)]\s")
_QS_RE = re.compile(
    r"(?:^|\n)\s*(?:Question|Q|Problem)\s*:|"
    r"\n\s*(?:What|Who|Which|How|Where|When|Why)\b", re.I)


def load(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def mean(v):
    return sum(v) / len(v) if v else 0.0


def score_row(row, e, strict):
    if e.get("error"):
        return 0.0
    content, task = e.get("content", ""), row.get("task", "")
    if task == "code_gen":
        q, _ = v2_code(content, row.get("reference", ""), row.get("fn"), row.get("tests"))
        return q
    fn = v2_factual if task == "factual_qa" else v2_reasoning
    return fn(content, row.get("reference", ""), strict=strict)


def audit(rows):
    per_tier = collections.defaultdict(list)
    per_task_tier = collections.defaultdict(lambda: collections.defaultdict(list))
    strict_tier = collections.defaultdict(list)
    shape = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        for t in TIERS:
            e = (r.get("tiers") or {}).get(t) or {}
            content = e.get("content", "") or ""
            q = score_row(r, e, strict=False)
            per_tier[t].append(q)
            per_task_tier[r.get("task", "")][t].append(q)
            strict_tier[t].append(score_row(r, e, strict=True))
            s = shape[t]
            s["n"] += 1
            s["chars"] += len(content)
            if _MC_RE.search(content):
                s["multichoice"] += 1
            if _QS_RE.search(content):
                s["invented_question"] += 1
            if e.get("error"):
                s["error"] += 1
    out = {
        "prompts": len(rows),
        "standard": {t: mean(per_tier[t]) for t in TIERS},
        "strict": {t: mean(strict_tier[t]) for t in TIERS},
        "per_task": {task: {t: mean(per_task_tier[task][t]) for t in TIERS} for task in TASKS},
        "shape": {},
    }
    for t in TIERS:
        s = shape[t]
        n = s["n"] or 1
        out["shape"][t] = {
            "mean_chars": round(s["chars"] / n, 1),
            "multichoice_pct": round(100.0 * s["multichoice"] / n, 1),
            "invented_question_pct": round(100.0 * s["invented_question"] / n, 1),
            "error_pct": round(100.0 * s["error"] / n, 1),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(BASE / "harness" / "oracle_v2.jsonl"))
    ap.add_argument("--framed", default=str(BASE / "harness" / "oracle_v2_fewshot.jsonl"))
    ap.add_argument("--out", default=str(BASE / "analysis" / "framing_compare.md"))
    ap.add_argument("--json", default=str(BASE / "analysis" / "framing_compare.json"))
    args = ap.parse_args()
    raw = audit(load(args.raw))
    framed = audit(load(args.framed))

    lines = [
        "## Prompt framing audit: raw vs few-shot\n",
        "Both columns are scored with the same metric functions; only the prompt "
        "sent to the tier changes. `strict` drops the lenient fallbacks.\n",
        "| collection | tier | standard Q | strict Q | mean chars | multi-choice % | invented question % |",
        "|---|---|---|---|---|---|---|",
    ]
    snap = {}
    for name, r in (("raw (bare prompt)", raw), ("few-shot frame", framed)):
        snap[name] = r
        for t in TIERS:
            sh = r["shape"][t]
            lines.append(
                f"| {name} | {t} | {r['standard'][t]:.3f} | {r['strict'][t]:.3f} | "
                f"{sh['mean_chars']:.0f} | {sh['multichoice_pct']:.1f} | "
                f"{sh['invented_question_pct']:.1f} |")
    lines.append("\n### Per-task standard quality\n")
    lines.append("| collection | task | turbo | vector | ultra |")
    lines.append("|---|---|---|---|---|")
    for name, r in (("raw", raw), ("few-shot", framed)):
        for task in TASKS:
            v = r["per_task"][task]
            lines.append(f"| {name} | {task} | {v['turbo']:.3f} | {v['vector']:.3f} | {v['ultra']:.3f} |")
    text = "\n".join(lines) + "\n"
    pathlib.Path(args.out).write_text(text, encoding="utf-8")
    pathlib.Path(args.json).write_text(json.dumps(snap, indent=1, sort_keys=True), encoding="utf-8")
    print(text)
    print(f"wrote {args.out} and {args.json}")


if __name__ == "__main__":
    main()
