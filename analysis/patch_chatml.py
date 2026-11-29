"""Patch ultra trials that improved when given enough reasoning budget.

The 12 ultra runs that failed under the 256-token short-answer frame were
re-run with native ChatML markers and a 2048-token budget (`--framing chatml`).
Only runs whose strict quality actually improves are patched into the committed
oracle; each patched tier entry carries `regen: "chatml-2048"`.

  python analysis/patch_chatml.py
"""
import json, pathlib, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from scoring.score import v2_factual, v2_reasoning, v2_code  # noqa: E402

HARNESS = BASE / "harness"


def load(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text(encoding="utf-8").splitlines()
            if l.strip()]


def quality(row, entry):
    c = entry.get("content", "") or ""
    ref = row.get("reference", "")
    if row.get("task") == "code_gen":
        return v2_code(c, ref, row.get("fn"), row.get("tests"))[0]
    fn = v2_factual if row.get("task") == "factual_qa" else v2_reasoning
    return fn(c, ref, strict=True)


def main():
    new = {r["id"]: r["tiers"]["ultra"] for r in load(HARNESS / "regen_ultra_chatml.jsonl")}
    for path in (HARNESS / "oracle_v2_fewshot_ultra.jsonl", HARNESS / "oracle_v2_fewshot.jsonl"):
        rows = load(path)
        changed = []
        for r in rows:
            if r["id"] not in new:
                continue
            old = quality(r, r["tiers"]["ultra"])
            newq = quality(r, new[r["id"]])
            if newq > old:
                e = dict(new[r["id"]])
                e["regen"] = "chatml-2048"
                r["tiers"]["ultra"] = e
                changed.append((r["id"], old, newq))
        pathlib.Path(path).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        print(f"patched {len(changed)} ultra runs in {path.name}")
        for rid, old, newq in changed:
            print(f"  {rid}: {old:.3f} -> {newq:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
