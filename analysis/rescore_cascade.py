"""Re-score the stored completions of an on-policy cascade file.

No new generation: the raw `content` of every recorded attempt is scored again
with the current scoring functions, and `quality` / `final_quality` are updated.
Used when the metric changes after a live collection.

  python analysis/rescore_cascade.py --in harness/cascade_onpolicy_fewshot_strict.jsonl \
      --out harness/cascade_onpolicy_fewshot_strict.jsonl --match strict
  python analysis/rescore_cascade.py --in harness/cascade_onpolicy.jsonl \
      --out harness/cascade_onpolicy.jsonl --match lenient
"""
import argparse, json, pathlib, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from scoring.score import v2_factual, v2_reasoning, v2_code  # noqa: E402


def quality_of(row, content, error=None, strict=False):
    if error or not content:
        return 0.0
    task, ref = row.get("task", ""), row.get("reference", "")
    if task == "code_gen":
        q, _ = v2_code(content, ref, row.get("fn"), row.get("tests"))
        return q
    fn = v2_factual if task == "factual_qa" else v2_reasoning
    return fn(content, ref, strict=strict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--match", choices=["strict", "lenient"], default="strict")
    args = ap.parse_args()
    strict = args.match == "strict"
    rows = [json.loads(l) for l in pathlib.Path(args.inp).read_text(encoding="utf-8").splitlines()
            if l.strip()]
    changed = 0
    for r in rows:
        for a in r.get("attempts", []):
            old = a.get("quality", 0.0)
            new = quality_of(r, a.get("content", ""), a.get("error"), strict=strict)
            if abs(old - new) > 1e-9:
                changed += 1
            a["quality"] = new
        final = r["attempts"][-1]
        r["final_quality"] = final["quality"]
    pathlib.Path(args.out).write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    print(f"re-scored {len(rows)} cascade requests ({changed} attempt qualities changed) "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
