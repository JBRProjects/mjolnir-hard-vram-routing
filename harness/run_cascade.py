"""On-policy verified cascade: walk the tiers on the real hardware.

Issue #2. `router/cascade.py` evaluates the cascade OFF-POLICY: it reads the
measured latency/quality of every attempted tier out of the oracle file and
hypothetically charges a switch between them. That is fine for the single-tier
policies, but for a cascade it bakes in two assumptions that only a live run
can check:

  * the verifier accepts/rejects at runtime exactly the answers it would
    accept/reject in hindsight (deterministic, but still an assumption about
    the *path* through the tiers);
  * a tier switch really costs what `harness/switch_cost.json` says.

This harness runs the cascade for real, one prompt at a time:

  turbo resident -> generate -> verify -> if rejected, kill turbo, load vector,
  generate -> verify -> ... -> ultra is a forced fallback.

Per request it records every attempt (tier, generation latency, load time,
verifier verdict, measured quality) and the resident-tier resets between
requests. Costs are reported in three flavours so the on-policy number can be
compared with the off-policy one on identical prompts:

  gen only              (generation latency of attempted tiers)
  + measured switch     (also the in-request eviction+load costs)
  + reset to turbo      (also the cost of making the cheap tier resident again
                         before the next request; a harness/setup artifact, not
                         part of the cascade path, reported separately)

--mock: DRY-RUN ONLY. Reuses the deterministic synthetic outputs from
harness/run_oracle.py and the recorded switch costs so the whole pipeline can
be exercised without a GPU. Mock data is labelled in every row and must never
be used for RESULTS.md.

Usage:
  python harness/run_cascade.py --split test --out harness/cascade_onpolicy.jsonl
  python harness/run_cascade.py --mock --split test --limit 12 \
      --out harness/cascade_onpolicy_smoke.jsonl
"""
import argparse, json, pathlib, subprocess, sys, time

BASE = pathlib.Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
HARNESS = pathlib.Path(__file__).resolve().parent
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from run_oracle import TIERS, mock_run_one, run_one          # noqa: E402
from prompt_format import format_prompt                      # noqa: E402
from router.cascade import gate, load_switch_costs           # noqa: E402
from scoring.extract import extract_answer, extract_code      # noqa: E402
from scoring.score import v2_code, v2_factual, v2_reasoning   # noqa: E402

TIER_ORDER = ["turbo", "vector", "ultra"]


def verifier_artifact(row, content):
    """Exactly the artefact the scorer/router.cascade see off-policy.

    scoring/score.py stores `extract_code(content)` for code tasks and
    `extract_answer(content)[:400]` otherwise. The off-policy verifier reads
    those stored artefacts, so the on-policy verifier must be handed the same
    thing rather than the raw completion (which contains the model's own
    conversation continuation).
    """
    if row.get("task") == "code_gen":
        return extract_code(content or "")
    return extract_answer(content or "")[:400]


def quality_of(row, content, error=None, strict=False):
    """Metric-v2 quality of one candidate, using the same functions as score.py."""
    if error or not content:
        return 0.0
    task, ref = row.get("task", ""), row.get("reference", "")
    if task == "factual_qa":
        return v2_factual(content, ref, strict=strict)
    if task == "code_gen":
        q, _ = v2_code(content, ref, row.get("fn"), row.get("tests"))
        return q
    return v2_reasoning(content, ref, strict=strict)


class TierManager:
    """Keep exactly one tier resident, using the same bringup.ps1 as cycle 2.

    stdout is never captured in a pipe: on Windows a piped caller keeps the
    redirected log handle of the spawned server open and would block until
    the server exits (see harness/measure_switch.ps1).
    """

    def __init__(self, eval_ctx=2048, mock=False, switch_ms=None, log_path=None):
        self.eval_ctx = eval_ctx
        self.mock = mock
        self.switch_ms = dict(switch_ms or {})
        self.log_path = pathlib.Path(log_path) if log_path else None
        self.current = None

    def _bringup(self, tier, kill=False):
        if self.mock:
            return float(self.switch_ms.get(tier, 0.0)), True
        cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File",
               str(HARNESS / "bringup.ps1"), "-Tier", tier]
        if kill:
            cmd.append("-Kill")
        else:
            cmd += ["-EvalCtx", str(self.eval_ctx)]
        t0 = time.perf_counter()
        out = open(self.log_path, "a", encoding="utf-8") if self.log_path else subprocess.DEVNULL
        try:
            rc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT,
                                check=False).returncode
            ok = rc == 0
        except Exception as exc:
            print(f"[cascade] bringup failed for {tier}: {exc}", file=sys.stderr)
            ok = False
        finally:
            if out is not subprocess.DEVNULL:
                out.close()
        return (time.perf_counter() - t0) * 1000.0, ok

    def ensure(self, tier):
        """Make `tier` resident. Returns (elapsed_ms, is_initial_setup)."""
        if self.current == tier:
            return 0.0, False
        setup = self.current is None
        if self.current is not None:
            self._bringup(self.current, kill=True)
        ms, ok = self._bringup(tier, kill=False)
        if not ok:
            raise RuntimeError(f"[cascade] {tier} did not become healthy; "
                               f"see {self.log_path or 'bringup log'}")
        self.current = tier
        return ms, setup

    def shutdown(self):
        if self.current is not None:
            self._bringup(self.current, kill=True)
            self.current = None


def run_prompt(row, mgr, args, runner=None):
    """Run one prompt through the verified cascade, recording every attempt.

    `runner(row, tier)` returns {content, latency_ms, error|None}; it is
    injectable so the control flow can be unit-tested without mock synthesis.
    """
    if runner is None:
        if args.mock:
            runner = lambda r, t: dict(mock_run_one(r, t))
        else:
            def runner(r, t):
                prompt, stop = format_prompt(r, args.framing)
                return run_one(TIERS[t], prompt, args.n_predict, args.timeout, stop=stop)

    # Every request starts at the cheap tier. The first load is harness setup;
    # a later load here is the reset from whatever tier the last request ended on.
    load_ms, setup = mgr.ensure("turbo")
    setup_ms = load_ms if setup else 0.0
    reset_ms = 0.0 if setup else load_ms

    attempts = []
    for idx, tier in enumerate(TIER_ORDER):
        switch_ms = 0.0
        if idx:
            switch_ms, _ = mgr.ensure(tier)
        res = runner(row, tier)
        content = res.get("content", "") or ""
        err = res.get("error")
        accepted = False
        if not err:
            accepted = gate(row.get("task", ""), verifier_artifact(row, content),
                            row.get("fn"), row.get("tests"))
        attempts.append({
            "tier": tier,
            "latency_ms": round(float(res.get("latency_ms", 0.0)), 1),
            "load_ms": round(float(switch_ms), 1),
            "accepted": bool(accepted),
            "quality": quality_of(row, content, err,
                                  strict=getattr(args, "match", "lenient") == "strict"),
            "error": err,
            "content": content,
            "timings": res.get("timings"),
        })
        if err:
            print(f"[cascade] {row['id']} {tier} ERROR: {str(err)[:120]}", file=sys.stderr)
        if accepted or tier == "ultra":   # ultra is a forced fallback
            break

    final = attempts[-1]
    gen_ms = sum(a["latency_ms"] for a in attempts)
    switch_total = sum(a["load_ms"] for a in attempts)
    return {
        "id": row["id"], "task": row.get("task", ""), "prompt": row.get("prompt", ""),
        "split": row.get("split", ""), "reference": row.get("reference", ""),
        "fn": row.get("fn"), "tests": row.get("tests"),
        "mode": "mock" if args.mock else "live",
        "framing": "mock" if args.mock else args.framing,
        "attempts": attempts,
        "final_tier": final["tier"], "final_quality": final["quality"],
        "gen_ms": round(gen_ms, 1),
        "switch_ms": round(switch_total, 1),
        "reset_ms": round(reset_ms, 1), "setup_ms": round(setup_ms, 1),
        "total_ms": round(gen_ms + switch_total, 1),
        "total_with_reset_ms": round(gen_ms + switch_total + reset_ms, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(BASE / "eval_prompts" / "prompts_v2.jsonl"))
    ap.add_argument("--out", default=str(HARNESS / "cascade_onpolicy.jsonl"))
    ap.add_argument("--split", choices=["test", "train", "all"], default="test",
                    help="which slice of the prompt set to run (default: held-out test split)")
    ap.add_argument("--mock", action="store_true",
                    help="dry run with deterministic synthetic outputs; NOT results")
    ap.add_argument("--limit", type=int, default=0, help="cap on prompts (0 = all)")
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--framing", choices=["chatml", "fewshot2", "fewshot", "raw"], default="fewshot",
                    help="fewshot (default) wraps each task prompt in a two-example "
                         "answer frame and sends stop tokens; raw reproduces the "
                         "cycle-2 bare-prompt collection")
    ap.add_argument("--match", choices=["lenient", "strict"], default="lenient",
                    help="lenient (default) keeps the metric-v2 fallbacks; strict "
                         "scores only the extracted final answer (use the same "
                         "value as scoring/score.py for the headline numbers)")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--eval-ctx", type=int, default=2048)
    ap.add_argument("--switch-cost", default=str(HARNESS / "switch_cost.json"),
                    help="recorded load times, used by --mock and by the comparison report")
    args = ap.parse_args()

    switch_ms = load_switch_costs(args.switch_cost)
    rows = [json.loads(l) for l in pathlib.Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.split != "all":
        rows = [r for r in rows if r.get("split") == args.split]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print("no prompts selected"); return 1

    mgr = TierManager(eval_ctx=args.eval_ctx, mock=args.mock, switch_ms=switch_ms,
                      log_path=HARNESS / "cascade_bringup.log")
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    print(f"[cascade] mode={'mock' if args.mock else 'live'} split={args.split} "
          f"prompts={len(rows)} -> {out_p}", flush=True)
    try:
        with out_p.open("w", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                rec = run_prompt(row, mgr, args)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if (i + 1) % 10 == 0 or i + 1 == len(rows):
                    print(f"[cascade] {i+1}/{len(rows)} final={rec['final_tier']} "
                          f"q={rec['final_quality']:.2f} attempts={len(rec['attempts'])}",
                          flush=True)
    finally:
        mgr.shutdown()

    n = len(rows)
    # re-read so the summary is about what was actually written
    written = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    q = sum(r["final_quality"] for r in written) / max(1, n)
    gen = sum(r["gen_ms"] for r in written) / max(1, n)
    sw = sum(r["switch_ms"] for r in written) / max(1, n)
    esc = sum(1 for r in written if len(r["attempts"]) > 1) / max(1, n)
    print(f"[cascade] wrote {out_p}: avg gen {gen:.0f} ms, avg switch {sw:.0f} ms, "
          f"quality {q:.3f}, escalation rate {esc:.1%}", flush=True)
    if args.mock:
        print("[cascade] MOCK DATA - pipeline validation only, not results", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
