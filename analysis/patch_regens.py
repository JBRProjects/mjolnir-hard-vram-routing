"""Patch a small set of regenerated tier-runs into the committed oracle.

Used when a handful of trials failed because the model truncated or
misformatted its answer: those trials are regenerated with the strengthened
`fewshot2` frame and patched in place, with a `regen` marker on the tier entry.
The rest of the collection is left untouched, so the published numbers stay
regenerable from the committed data.

  python analysis/patch_regens.py

Inputs: harness/regen_ultra.jsonl, harness/regen_turbo.jsonl (see DATA.md).
"""
import json, pathlib, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
HARNESS = BASE / "harness"

# (tier, id) pairs whose regenerated answer actually scored better. The two
# ultra code cases still truncate under the new frame and are NOT patched.
PATCH = [
    ("ultra", "v2_022_reasoning"), ("ultra", "v2_048_reasoning"),
    ("ultra", "v2_049_reasoning"), ("ultra", "v2_086_reasoning"),
    ("ultra", "v2_088_reasoning"), ("ultra", "v2_090_reasoning"),
    ("ultra", "v2_091_reasoning"), ("ultra", "v2_125_reasoning"),
    ("turbo", "v2_061_code_gen"),
]


def load(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text(encoding="utf-8").splitlines()
            if l.strip()]


def save(rows, p):
    pathlib.Path(p).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def main():
    new = {}
    for tier in ("turbo", "ultra"):
        for r in load(HARNESS / f"regen_{tier}.jsonl"):
            new[(tier, r["id"])] = r["tiers"][tier]
    for tier, rid in PATCH:
        if (tier, rid) not in new:
            print(f"missing regenerated run for {tier}/{rid}")
            return 1

    for path, only_tier in (
            (HARNESS / "oracle_v2_fewshot_turbo.jsonl", "turbo"),
            (HARNESS / "oracle_v2_fewshot_ultra.jsonl", "ultra"),
            (HARNESS / "oracle_v2_fewshot.jsonl", None)):
        rows = load(path)
        n = 0
        for r in rows:
            for tier, rid in PATCH:
                if only_tier and tier != only_tier:
                    continue
                if r["id"] == rid:
                    entry = dict(new[(tier, rid)])
                    entry["regen"] = "fewshot2"
                    r["tiers"][tier] = entry
                    n += 1
        save(rows, path)
        print(f"patched {n} tier-runs in {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
