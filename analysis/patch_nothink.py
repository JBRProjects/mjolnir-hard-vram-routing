"""Patch ultra rows fixed by Qwen3.5's native "thinking off" template prefix.

Same hardware, engine and temperature as the original collection; only the
assistant-turn prefix changes to the empty <think></think> sequence the model's
own chat template emits when enable_thinking=false. Improved rows carry
`regen: "qwen35-nothink"`.

  python analysis/patch_nothink.py
"""
import json, pathlib, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from scoring.score import v2_factual, v2_reasoning, v2_code  # noqa: E402

HARNESS = BASE / "harness"


def load(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text(encoding="utf-8").splitlines()
            if l.strip()]


def q(row, e):
    c = e.get("content", "") or ""
    ref = row.get("reference", "")
    if row.get("task") == "code_gen":
        return v2_code(c, ref, row.get("fn"), row.get("tests"))[0]
    fn = v2_factual if row.get("task") == "factual_qa" else v2_reasoning
    return fn(c, ref, strict=True)


def main():
    new = {r["id"]: r["tiers"]["ultra"] for r in load(HARNESS / "nothink_ultra.jsonl")}
    for path in (HARNESS / "oracle_v2_fewshot.jsonl", HARNESS / "oracle_v2_fewshot_ultra.jsonl"):
        rows = load(path)
        changed = []
        for r in rows:
            if r["id"] not in new:
                continue
            old = q(r, r["tiers"]["ultra"])
            fresh = new[r["id"]]
            newq = q(r, fresh)
            if newq > old:
                e = dict(fresh)
                e["regen"] = "qwen35-nothink"
                r["tiers"]["ultra"] = e
                changed.append((r["id"], old, newq))
        pathlib.Path(path).write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
        print(f"{path.name}: patched {len(changed)}")
        for rid, old, newq in changed:
            print(f"  {rid}: {old:.3f} -> {newq:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
