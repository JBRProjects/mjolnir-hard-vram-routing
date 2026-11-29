"""Build the two ChatML-vs-fewshot tables.

Generic table: the same 12 random held-out prompts run on all three tiers.
Reasoning table: ultra's 12 original failures (a harder, selected set).

  python analysis/chatml_tables.py
  -> analysis/chatml_tables.md / .json
"""
import json, pathlib, statistics as st, subprocess, sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from scoring.score import v2_factual, v2_reasoning, v2_code  # noqa: E402

HARNESS = BASE / "harness"
TIERS = ("turbo", "vector", "ultra")


def load(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text(encoding="utf-8").splitlines()
            if l.strip()]


def git_load(spec):
    out = subprocess.run(["git", "show", spec], capture_output=True, text=True,
                         check=True).stdout
    return [json.loads(l) for l in out.splitlines() if l.strip()]


def quality(row, entry):
    c = entry.get("content", "") or ""
    ref = row.get("reference", "")
    if row.get("task") == "code_gen":
        return v2_code(c, ref, row.get("fn"), row.get("tests"))[0]
    fn = v2_factual if row.get("task") == "factual_qa" else v2_reasoning
    return fn(c, ref, strict=True)


def summarise(rows, old_rows, tier, ids):
    old = {r["id"]: r for r in old_rows}
    q_old, q_new, lat_old, lat_new = [], [], [], []
    for rid in ids:
        o = old[rid]
        n = next(r for r in rows if r["id"] == rid)
        q_old.append(quality(o, o["tiers"][tier]))
        q_new.append(quality(o, n["tiers"][tier]))
        lat_old.append(o["tiers"][tier]["latency_ms"])
        lat_new.append(n["tiers"][tier]["latency_ms"])
    def ms(v):
        return round(st.mean(v) / 1000, 1), round(st.median(v) / 1000, 1)
    return {
        "n": len(ids),
        "quality": [round(st.mean(q_old), 3), round(st.mean(q_new), 3)],
        "latency_mean_s": [round(st.mean(lat_old) / 1000, 1), round(st.mean(lat_new) / 1000, 1)],
        "latency_median_s": [round(st.median(lat_old) / 1000, 1), round(st.median(lat_new) / 1000, 1)],
    }


def table(snap):
    lines = ["| tier | n | quality few→ChatML | latency mean few→ChatML (s) | latency median few→ChatML (s) |",
             "|---|---|---|---|---|"]
    for t, v in snap.items():
        lines.append(f"| {t} | {v['n']} | {v['quality'][0]:.3f} → {v['quality'][1]:.3f} | "
                     f"{v['latency_mean_s'][0]:.1f} → {v['latency_mean_s'][1]:.1f} | "
                     f"{v['latency_median_s'][0]:.1f} → {v['latency_median_s'][1]:.1f} |")
    return "\n".join(lines)


def main():
    few = load(HARNESS / "oracle_v2_fewshot.jsonl")
    # pre-repair few-shot values for ultra's 12 failures
    pre = git_load("46681b4:harness/oracle_v2_fewshot.jsonl")

    generic, reasoning = {}, {}
    for tier in TIERS:
        p = HARNESS / f"chatml_probe_{tier}.jsonl"
        if not p.exists():
            print(f"missing {p}")
            return 1
        rows = load(p)
        ids = [r["id"] for r in rows]
        generic[tier] = summarise(rows, few, tier, ids)
    rows = load(HARNESS / "regen_ultra_chatml.jsonl")
    reasoning["ultra (own failures)"] = summarise(rows, pre, "ultra", [r["id"] for r in rows])

    text = (
        "## ChatML + 2048 tokens vs the standard few-shot frame\n\n"
        "Both tables use strict scoring on the same prompts; `few→ChatML` is the "
        "change. Latency is wall-clock around the HTTP request, CPU-only engine, "
        "4 threads, `-c 2048`, temperature 0.\n\n"
        "### Generic: the same 12 random held-out prompts on all three tiers\n\n"
        + table(generic) + "\n\n"
        "### Reasoning-specific: ultra's 12 original failures (selected set)\n\n"
        + table(reasoning) + "\n\n"
        "The two sets differ: only `v2_037_code_gen` appears in both. The reasoning "
        "table is a selected set of known failures and is not comparable to the "
        "generic sample as an estimate of average behaviour.\n"
    )
    (BASE / "analysis" / "chatml_tables.md").write_text(text, encoding="utf-8")
    (BASE / "analysis" / "chatml_tables.json").write_text(
        json.dumps({"generic": generic, "reasoning": reasoning}, indent=1, sort_keys=True),
        encoding="utf-8")
    print(text)
    print("wrote analysis/chatml_tables.md and analysis/chatml_tables.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
