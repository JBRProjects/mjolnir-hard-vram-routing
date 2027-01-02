"""Unit tests for MJOLNIR (run: python tests/test_mjolnir.py).

Covers the pieces that the paper's numbers depend on:
  * format-neutral extraction (trimming, answer extraction, normalization, matching)
  * execution-based code scoring (correct / wrong / prose / crash)
  * the v2 scorer end-to-end on synthetic rows
  * the routers (heuristic, confidence cascade, verified cascade)
  * the eval-set builder invariants (60 items per task, gold soundness, no leakage)
No third-party dependencies: runnable in CI without pytest.
"""
import json, pathlib, subprocess, sys, tempfile
from types import SimpleNamespace

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from scoring.extract import (answer_match, extract_answer, extract_code,
                              normalize_answer, repair_code, trim_continuation)
from scoring.exec_tests import run_tests, score_code_exec
from scoring.score import v2_code, v2_factual, v2_reasoning, judge_agreement
from scoring import judge
from router.heuristic import route
from router.cascade import cascade, cascade_verified, confidence_proxy, gate
from harness.run_cascade import TierManager, run_prompt, verifier_artifact

FAILS = []


def check(name, cond, extra=""):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {extra}")
        FAILS.append(name)


def test_trim():
    print("trim_continuation")
    check("cuts Human: turn", trim_continuation(" Paris.Human: next question") == "Paris.")
    check("cuts newline Human:", trim_continuation("a\nHuman: b") == "a")
    check("keeps answer text", trim_continuation("Answer: 42") == "Answer: 42")
    check("cuts chat template end", trim_continuation("hi<|im_end|>tail") == "hi")
    check("lowercase q: is kept", "q: value" in trim_continuation("q: value"))
    check("strips closed think block", trim_continuation("<think>draft 99</think>\nAnswer: 42") == "Answer: 42")
    check("unclosed think drops the tail", trim_continuation("pre <think>still thinking") == "pre")
    check("empty think block removed", trim_continuation("<think>\n\n</think>\n\nParis.") == "Paris.")


def test_extract_answer():
    print("extract_answer")
    check("bold answer", answer_match(extract_answer("**Answer:** 150 km"), "150"))
    check("plain answer", answer_match(extract_answer("Answer: 0.05"), "0.05"))
    check("boxed", answer_match(extract_answer("so \\boxed{72}"), "72"))
    check("the answer is", answer_match(extract_answer("The answer is 391."), "391"))
    check("last line fallback", answer_match(extract_answer("blah\nParis"), "Paris"))
    check("currency ignored", answer_match(extract_answer("Answer: $0.05"), "0.05"))
    check("fraction equals decimal", answer_match(extract_answer("Answer: 0.75"), "3/4"))
    check("fraction matches fraction", answer_match(extract_answer("Answer: 2/5"), "2/5"))
    check("LaTeX frac matches gold fraction", answer_match(extract_answer(r"Answer: \(\frac{1}{4}\)"), "1/4"))
    check("LaTeX frac equals decimal", answer_match(extract_answer(r"Answer: \(\frac{3}{4}\)"), "0.75"))
    check("think trace does not shadow final answer",
          answer_match(extract_answer("<think>maybe 99? **Answer:** 7</think>\n\n**11 players**"), "11"))
    check("thousands separator", answer_match(extract_answer("Answer: 2,598,960"), "2598960"))
    check("wrong answer rejected", not answer_match(extract_answer("Answer: 12"), "150"))
    check("normalize strips articles", normalize_answer("The Paris.") == "paris")


def test_extract_code():
    print("extract_code")
    code = "text\n```python\ndef f(x):\n    return x\n```\nmore"
    check("fenced block", extract_code(code).startswith("def f(x):"))
    check("bare code", extract_code("sure:\ndef f(x):\n    return x").startswith("def f(x):"))
    check("prose -> empty", extract_code("Write a function that adds numbers.") == "")
    prefixed = (" No need to import any module. No need to use any loop. "
                "def is_prime(n):\n    return n in (2, 3, 5, 7)")
    got = extract_code(prefixed, "is_prime")
    check("prose-prefixed code is found by function name", got.startswith("def is_prime(n):"))
    check("prose-prefixed code still executes", score_code_exec(repair_code(got, "is_prime"), "is_prime",
                                                                [{"args": [7], "expected": True}]) == 1.0)
    # regression (T4): the trace mentions `def fn` in prose before the real code
    traced = ("<think>\nThe user wants `def factorial(n):` computed iteratively...\n</think>\n\n"
              "def factorial(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r")
    got = extract_code(traced, "factorial")
    check("code after </think> wins over trace mention", got.startswith("def factorial(n):"))
    check("post-think code executes", score_code_exec(repair_code(got, "factorial"), "factorial",
                                                      [{"args": [5], "expected": 120}]) == 1.0)
    unclosed = "<think>\nstill thinking about `def f(x):` ..."
    check("unclosed think yields no code", extract_code(unclosed, "f") == "")


def test_exec():
    print("exec_tests")
    tests = [{"args": [7], "expected": True}, {"args": [9], "expected": False}]
    good = "def is_prime(n):\n    return n in (2,3,5,7,11,13)"
    check("correct code scores 1.0", score_code_exec(good, "is_prime", tests) == 1.0)
    half = "def is_prime(n):\n    return True"
    check("partially correct scores 0.5", score_code_exec(half, "is_prime", tests) == 0.5)
    check("prose scores 0.0", score_code_exec("no code here", "is_prime", tests) == 0.0)
    check("missing function scores 0.0", score_code_exec("def other():\n    pass", "is_prime", tests) == 0.0)
    r = run_tests("def is_prime(n):\n    raise ValueError('x')", "is_prime", tests)
    check("raising candidate is a failed test, not a crash", r["error"] is None and r["passed"] == 0)
    r = run_tests("import os\ndef is_prime(n):\n    return True", "is_prime", tests)
    check("forbidden import is blocked", r["error"] is not None and r["passed"] == 0)


def test_repair_code():
    print("repair_code")
    truncated = ("def is_prime(n):\n    if n < 2:\n        return False\n"
                 "    return True\n"
                 "def is_prime(n):\n    if n <= 1:\n        ret")   # cut mid-statement
    fixed = repair_code(truncated, "is_prime")
    check("truncated repetition is repaired", "return True" in fixed and fixed.count("def is_prime") == 1)
    good = "def f(x):\n    return x"
    check("valid code is unchanged", repair_code(good, "f") == good)
    broken = "def f(x):\n    retur"
    check("unrepairable code is returned as is", repair_code(broken, "f") == broken)
    with_import = "import heapq\n\ndef merge_sorted(a, b):\n    return list(heapq.merge(a, b))"
    fixed = repair_code(with_import, "merge_sorted")
    check("module import survives repair", "import heapq" in fixed)
    check("import-using candidate executes after repair",
          score_code_exec(fixed, "merge_sorted",
                          [{"args": [[1, 3], [2]], "expected": [1, 2, 3]},
                           {"args": [[], [1]], "expected": [1]}]) == 1.0)
    with_helper = ("def _dbl(x):\n    return 2 * x\n\n"
                   "def f(x):\n    return _dbl(x) + 1\n\nprint(f(10))")
    fixed = repair_code(with_helper, "f")
    check("helper def survives repair, example call dropped",
          "_dbl" in fixed and "print" not in fixed)


def test_scorer_v2():
    print("scorer v2")
    check("factual match", v2_factual("The capital of France is Paris.", "Paris") == 1.0)
    check("factual miss", v2_factual("The capital of France is Lyon.", "Paris") == 0.0)
    check("factual ignores continuation", v2_factual(" Paris.Human: garbage", "Paris") == 1.0)
    check("reasoning bold answer", v2_reasoning("reasoning\n**Answer:** 150", "150") == 1.0)
    check("reasoning miss", v2_reasoning("reasoning\n**Answer:** 99", "150") == 0.0)
    q, detail = v2_code("```python\ndef add(a, b):\n    return a + b\n```", "", "add",
                        [{"args": [1, 2], "expected": 3}])
    check("code via unit tests", q == 1.0)
    q, _ = v2_code("no code", "", "add", [{"args": [1, 2], "expected": 3}])
    check("code without code scores 0", q == 0.0)
    q, _ = v2_code("def add(a, b):\n    return a - b", "", "add",
                   [{"args": [1, 2], "expected": 3}])
    check("wrong code scores 0", q == 0.0)


def test_routers():
    print("routers")
    check("heuristic code -> turbo", route("Write Python factorial(n). Output code only.") in ("turbo", "vector"))
    check("heuristic reason -> ultra", route("Why is the sky blue? Explain the steps.") == "ultra")
    check("confidence proxy empty", confidence_proxy("") == 0.0)
    check("confidence cascade picks turbo", cascade({"turbo": 0.9}) == "turbo")
    check("confidence cascade falls back", cascade({"turbo": 0.0, "vector": 0.0}) == "ultra")
    # verified gate: code task with unit tests
    good = {"turbo": "```python\ndef add(a, b):\n    return a + b\n```"}
    bad = {"turbo": "I cannot help with that.", "vector": "Still no code."}
    lat = {"turbo": 1000.0, "vector": 2000.0, "ultra": 3000.0}
    tier, cost = cascade_verified("code_gen", good, lat, "add", [{"args": [1, 2], "expected": 3}])
    check("verified cascade accepts turbo", tier == "turbo" and cost == 1000.0)
    tier, cost = cascade_verified("code_gen", bad, lat, "add", [{"args": [1, 2], "expected": 3}])
    check("verified cascade escalates and pays for every attempt",
          tier == "ultra" and cost == 6000.0, f"{tier} {cost}")
    # measured eviction/load cost is charged per escalation
    tier, cost = cascade_verified("code_gen", bad, lat, "add", [{"args": [1, 2], "expected": 3}],
                                  switch_ms={"vector": 11260.0, "ultra": 11310.0})
    check("verified cascade charges the measured tier switch",
          tier == "ultra" and cost == 6000.0 + 11260.0 + 11310.0, f"{tier} {cost}")
    check("gate rejects prose for code", not gate("code_gen", "no code", "add", [{"args": [1], "expected": 1}]))
    check("gate accepts an answer for QA", gate("factual_qa", "Answer: Paris"))


def test_judge_clients():
    print("judge clients (secondary metric)")
    check("verdict YES", judge.parse_verdict("YES") == "yes")
    check("verdict NO with prose", judge.parse_verdict("No, the answer is wrong.") == "no")
    check("verdict markdown", judge.parse_verdict("**NO**") == "no")
    check("final verdict wins over reflexive opener",
          judge.parse_verdict("No, the candidate is correct.\nVERDICT: YES") == "yes")
    check("verdict unparsable", judge.parse_verdict("I cannot decide") is None)
    check("verdict empty", judge.parse_verdict("") is None)

    row = {"id": "j1", "task": "factual_qa", "prompt": "capital of France?",
           "reference": "Paris", "tiers": {
               "turbo": {"content": "The answer is Paris.\nHuman: next question",
                         "quality": 1.0, "error": None},
               "vector": {"content": "Answer: London.", "quality": 0.0, "error": None}}}
    msgs = judge.build_messages(row, row["tiers"]["turbo"]["content"], 1500)
    check("chat messages have system + user", len(msgs) == 2 and msgs[0]["role"] == "system")
    check("candidate is trimmed before judging",
          "Paris" in msgs[1]["content"] and "Human: next question" not in msgs[1]["content"])
    check("expected answer is in the prompt", "Paris" in msgs[1]["content"])

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "judge_calls.jsonl"
        cache = judge.JudgeCache(p)
        key = judge.cache_key(msgs)
        cache.put(key, "yes", "YES")
        cache.save()
        reloaded = judge.JudgeCache(p)
        check("judge cache round-trips", reloaded.get(key)["verdict"] == "yes")

        # mode=all judges both tiers; the cache must suppress a second call
        client = judge.MockJudge()
        judged, meta = judge.run_judge_chat([row], client, 10, mode="all", cache=reloaded)
        check("judge walks all tiers", sorted(judged["j1"]) == ["turbo", "vector"])
        check("cache hit recorded", meta["cached"] >= 1)
        check("cached verdict is used", judged["j1"]["turbo"] == 1.0)

        offline_judged, offline_meta = judge.run_judge_chat(
            [row], client, 10, mode="all", cache=reloaded, offline=True)
        check("offline mode needs no calls", offline_meta["calls"] == 0)
        check("offline reproduces cached verdicts", offline_judged == judged)

    ag = judge_agreement(
        [{"id": "x", "tiers": {"turbo": {"quality": 1.0}}}], {"x": {"turbo": 1.0}})
    check("agreement/kappa on a perfect match", ag["agreement"] == 1.0 and ag["judged"] == 1)
    flipped = judge_agreement(
        [{"id": "a", "tiers": {"turbo": {"quality": 1.0}}},
         {"id": "b", "tiers": {"turbo": {"quality": 0.0}}}],
        {"a": {"turbo": 0.0}, "b": {"turbo": 1.0}})
    check("kappa is computed from matching-category marginals",
          flipped["agreement"] == 0.0 and abs(flipped["kappa"] + 1.0) < 1e-9, str(flipped))


def test_onpolicy_cascade():
    print("on-policy cascade harness")
    mgr = TierManager(mock=True, switch_ms={"turbo": 3900.0, "vector": 11260.0, "ultra": 11310.0})
    ms, setup = mgr.ensure("turbo")
    check("first load is harness setup", setup and ms == 3900.0)
    check("same tier costs nothing", mgr.ensure("turbo") == (0.0, False))
    ms, setup = mgr.ensure("vector")
    check("escalation pays the measured switch", not setup and ms == 11260.0)

    args = SimpleNamespace(mock=True, n_predict=128, timeout=10)
    code_row = {"id": "t_code", "task": "code_gen", "prompt": "add", "split": "test",
                "reference": "", "fn": "add", "tests": [{"args": [1, 2], "expected": 3}]}
    outputs = {"turbo": "```python\ndef add(a, b):\n    return a - b\n```",
               "vector": "```python\ndef add(a, b):\n    return a + b\n```",
               "ultra": "```python\ndef add(a, b):\n    return a + b\n```"}
    TIERS = ["turbo", "vector", "ultra"]
    def runner(row, tier):
        return {"content": outputs[tier], "latency_ms": 1000.0 * (TIERS.index(tier) + 1), "error": None}
    mgr = TierManager(mock=True, switch_ms={"turbo": 3900.0, "vector": 11260.0, "ultra": 11310.0})
    rec = run_prompt(code_row, mgr, args, runner=runner)
    check("verifier rejects failing unit tests at runtime", not rec["attempts"][0]["accepted"])
    check("escalation stops at the first verified tier", rec["final_tier"] == "vector" and len(rec["attempts"]) == 2)
    check("on-policy records the real quality", rec["final_quality"] == 1.0)
    check("on-policy charges only the in-request switch", rec["switch_ms"] == 11260.0 and rec["reset_ms"] == 0.0)
    check("first tier load recorded as setup", rec["setup_ms"] == 3900.0)

    # a later request starts at turbo and pays the reset from the previous final tier
    rec2 = run_prompt(code_row, mgr, args, runner=runner)
    check("reset to turbo is recorded separately", rec2["reset_ms"] == 3900.0)

    # QA verifier checks well-formedness, not correctness: a wrong but well-formed
    # answer short-circuits the cascade. That is the behaviour the on-policy run
    # is meant to expose (off-policy cannot see it).
    qa_row = {"id": "t_qa", "task": "factual_qa", "prompt": "capital of France?", "split": "test",
              "reference": "Paris", "fn": None, "tests": None}
    qa_out = {"turbo": "Answer: London.", "vector": "Answer: Paris.", "ultra": "Answer: Paris."}
    rec3 = run_prompt(qa_row, mgr, args, runner=lambda r, t: {
        "content": qa_out[t], "latency_ms": 100.0, "error": None})
    check("well-formed wrong answer stops the cascade", len(rec3["attempts"]) == 1)
    check("final quality is the measured answer, not the presumed one", rec3["final_quality"] == 0.0)
    check("verifier artefact mirrors the scorer", verifier_artifact(qa_row, "Answer: London.") == "London")


def test_prompt_set():
    print("eval set")
    spec = subprocess.run([sys.executable, str(BASE / "eval_prompts" / "build_prompts_v2.py"), "--self-test"],
                          capture_output=True, text=True)
    check("v2 builder self-test passes", spec.returncode == 0, spec.stdout + spec.stderr)
    rows = [json.loads(l) for l in (BASE / "eval_prompts" / "prompts_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    check("180 items", len(rows) == 180, str(len(rows)))
    tasks = {t: sum(1 for r in rows if r["task"] == t) for t in ("factual_qa", "code_gen", "reasoning")}
    check("60 items per task", all(v == 60 for v in tasks.values()), str(tasks))
    check("prompts are distinct", len({r["prompt"] for r in rows}) == 180)
    check("every reasoning item has a gold answer",
          all(r["reference"] for r in rows if r["task"] == "reasoning"))
    check("every code item has unit tests",
          all(r.get("tests") and r.get("fn") for r in rows if r["task"] == "code_gen"))
    splits = {r["id"] for r in rows}
    check("ids unique", len(splits) == 180)


def test_prompt_format():
    print("prompt framing")
    from harness.prompt_format import (format_prompt, COMMON_STOP,
                                       EXAMPLE_QUESTIONS, FACTUAL_TMPL,
                                       REASON_TMPL, CODE_TMPL,
                                       REASON_TMPL_V2, CODE_TMPL_V2)
    q = "Which language did Guido van Rossum create?"
    text, stop = format_prompt({"task": "factual_qa", "prompt": q})
    check("factual keeps the question", q in text)
    check("factual has two worked examples", text.count("Question:") == 3)
    check("factual asks for the answer", text.rstrip().endswith("Answer:"))
    check("stop list includes turn ends", "<|endoftext|>" in stop and "</s>" in stop)
    check("stop list cuts invented questions", "\nQuestion:" in stop)

    rtext, rstop = format_prompt({"task": "reasoning", "prompt": "What is 2+2?"})
    check("reasoning ends with Work:", rtext.rstrip().endswith("Work:"))
    check("reasoning stop has no code fence", "```" not in rstop)

    ctext, cstop = format_prompt({"task": "code_gen", "prompt": "Write f(x)."})
    check("code opens a python fence", ctext.rstrip().endswith("```python"))
    check("code stops at the closing fence", "```" in cstop)

    raw, raw_stop = format_prompt({"task": "factual_qa", "prompt": q}, framing="raw")
    check("raw framing is the bare prompt", raw == q and raw_stop == [])
    check("common stop list is not mutated", "```" not in COMMON_STOP)

    v2, v2_stop = format_prompt({"task": "reasoning", "prompt": q}, framing="fewshot2")
    check("fewshot2 forbids think blocks", "<think>" in v2 and "Never write <think>" in v2)
    check("fewshot2 has two worked examples", v2.count("Problem:") == 3)
    check("fewshot2 stops at next problem", "\nProblem:" in v2_stop)
    check("fewshot2 stops at bold question", "**Question:" in v2_stop)
    v2c, v2c_stop = format_prompt({"task": "code_gen", "prompt": "Return {a: 1}."},
                                  framing="fewshot2")
    check("fewshot2 code keeps braces", "Return {a: 1}." in v2c)
    check("fewshot2 code stops at fence", "```" in v2c_stop)

    ch, ch_stop = format_prompt({"task": "reasoning", "prompt": q}, framing="chatml")
    check("chatml wraps user turn", ch.startswith("<|im_start|>user\n")
          and ch.endswith("<|im_start|>assistant\n"))
    check("chatml keeps question", q in ch)
    check("chatml stops at turn end", "<|im_end|>" in ch_stop)

    nh, nh_stop = format_prompt({"task": "reasoning", "prompt": q}, framing="nothink")
    check("nothink emits empty think block", "<think>\n\n</think>" in nh)
    check("nothink stops at turn end", "<|im_end|>" in nh_stop)

    brace = format_prompt({"task": "code_gen", "prompt": "Return {a: 1}."})[0]
    check("braces in prompts survive", "Return {a: 1}." in brace)

    all_tmpl = (FACTUAL_TMPL + REASON_TMPL + CODE_TMPL +
                REASON_TMPL_V2 + CODE_TMPL_V2)
    check("example list matches templates",
          all(eq in all_tmpl for eq in EXAMPLE_QUESTIONS))
    prompts = [r["prompt"] for r in
               (json.loads(l) for l in
                (BASE / "eval_prompts" / "prompts_v2.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip())]
    contaminated = [eq for eq in EXAMPLE_QUESTIONS
                    if any(eq in p for p in prompts)]
    check("no worked example is an eval item", not contaminated, str(contaminated))


def main():
    for t in (test_trim, test_extract_answer, test_extract_code, test_repair_code,
              test_exec, test_scorer_v2, test_routers, test_judge_clients,
              test_onpolicy_cascade, test_prompt_set, test_prompt_format):
        t()
    if FAILS:
        print(f"\n{len(FAILS)} FAILURES: {FAILS}")
        sys.exit(1)
    print("\nall unit checks OK")


if __name__ == "__main__":
    main()
