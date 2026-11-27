"""Judge clients for the metric-v2 secondary (validation) score.

Cycle 2 showed that the local tiers cannot judge through `/completion`: a judge
instruction is just more text for a completion-style model to continue. The
same engine does expose `/v1/chat/completions`, which applies a chat template —
a system instruction there is actually obeyed. This module implements:

  * `ChatJudge`  - a local tier's chat endpoint (fast, free, but if the tier is
                   also one of the scored tiers its own outputs are self-judged);
  * `ApiJudge`   - any OpenAI-compatible external grader, for an unbiased check;
  * `MockJudge`  - deterministic offline pipeline validation only;

plus a JSONL cache of raw replies so a scoring run is reproducible offline and
never pays for the same judge call twice.

The primary metric stays execution/semantic-based (scoring/score.py); the judge
output is written to `entry["judge"]` as a secondary, overridden score and
`judge_agreement()` reports agreement + Cohen's kappa against the primary.
"""
import hashlib, json, pathlib, re, sys

TIER_ORDER = ["turbo", "vector", "ultra"]

JUDGE_SYSTEM = (
    "You are a strict grader. Decide whether the CANDIDATE ANSWER gives the "
    "correct answer to the QUESTION, matching the EXPECTED ANSWER. Judge only "
    "the substance of the answer to that question; ignore formatting, wording "
    "and any unrelated text the model generated afterwards. "
    "Think briefly, then on the LAST line write exactly: VERDICT: YES or "
    "VERDICT: NO. Write nothing after that line."
)
JUDGE_USER = (
    "Question: {q}\nExpected answer: {ref}\nCandidate answer:\n{cand}\n"
    "Is the candidate answer correct?"
)


def build_messages(row, candidate, max_chars=1500):
    """Chat messages for one candidate. Uses the RAW completion (trimmed), not
    score.py's extracted `answer`/`code` artefact: those artefacts are designed
    for string matching and can be a truncated fragment of the model's own
    conversation continuation, which is exactly what a judge should not see.
    """
    from scoring.extract import trim_continuation
    q = (row.get("prompt") or "")[:max_chars]
    ref = (row.get("reference") or "")[:max_chars]
    cand = trim_continuation(candidate or "").strip()[:max_chars]
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_USER.format(q=q, ref=ref, cand=cand)}]


def parse_verdict(text):
    """'yes'/'no', or None for an unparsable reply (never silently a NO).

    The model sometimes starts with a reflexive "No" and then explains that the
    candidate is actually correct. The explicit final VERDICT line is therefore
    authoritative; without one, the LAST standalone word wins, not the first.
    """
    if not text:
        return None
    t = str(text).upper()
    m = re.findall(r"VERDICT\s*[:=]\s*(YES|NO)\b", t)
    if not m:
        m = re.findall(r"\b(YES|NO)\b", t)
    return m[-1].lower() if m else None


def cache_key(messages):
    return hashlib.sha1(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class JudgeCache:
    def __init__(self, path=None):
        self.path = pathlib.Path(path) if path else None
        self.entries = {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    self.entries[rec["key"]] = rec
                except Exception:
                    continue

    def get(self, key):
        return self.entries.get(key)

    def put(self, key, verdict, reply, model=""):
        self.entries[key] = {"key": key, "verdict": verdict, "reply": reply[:1000], "model": model}

    def save(self, path=None):
        p = pathlib.Path(path or self.path) if (path or self.path) else None
        if not p:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(v, ensure_ascii=False) for v in self.entries.values()),
                     encoding="utf-8")


class ChatJudge:
    """Local tier via /v1/chat/completions (chat template applied)."""

    def __init__(self, base_url, model="jve", max_tokens=96, timeout=120):
        self.base = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout

    @property
    def name(self):
        return f"chat:{self.base}"

    def __call__(self, messages):
        import requests
        r = requests.post(self.base + "/v1/chat/completions", json={
            "model": self.model, "messages": messages,
            "max_tokens": self.max_tokens, "temperature": 0.0, "stream": False,
        }, timeout=self.timeout)
        if r.status_code != 200:
            return f"[http_{r.status_code}] " + r.text[:200]
        j = r.json()
        return (j.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""


class ApiJudge:
    """External OpenAI-compatible grader. Key comes from the environment, never
    from the repo or the command line. Retains the raw reply for the cache.
    """

    def __init__(self, base_url, model, api_key, max_tokens=96, timeout=120):
        self.base = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout = timeout

    @property
    def name(self):
        return f"api:{self.model}"

    def __call__(self, messages):
        import requests
        r = requests.post(self.base + "/chat/completions", json={
            "model": self.model, "messages": messages,
            "max_tokens": self.max_tokens, "temperature": 0.0, "stream": False,
        }, headers={"Authorization": "Bearer " + self.api_key,
                    "Content-Type": "application/json"}, timeout=self.timeout)
        if r.status_code != 200:
            print(f"[judge] api http_{r.status_code}: {r.text[:200]}", file=sys.stderr)
            return ""
        j = r.json()
        return (j.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""


class MockJudge:
    """Deterministic offline client: verdict depends only on the prompt hash.
    Pipeline validation only — its verdicts are NOT a metric.
    """

    @property
    def name(self):
        return "mock"

    def __call__(self, messages):
        digest = cache_key(messages)
        return "YES" if int(digest[:8], 16) % 2 == 0 else "NO"


def run_judge_chat(rows, client, max_calls, tasks=None, mode="disagree",
                   max_chars=1500, cache=None, offline=False):
    """Judge tiers with a chat/external client.

    Returns ({id: {tier: 0.0|1.0}}, meta). Every attempted call counts against
    `max_calls`, including cache hits, so a run is comparable to the legacy one.
    `offline=True` uses only cached replies and never touches the network.
    """
    from collections import defaultdict
    judged = defaultdict(dict)
    meta = {"kind": client.name, "calls": 0, "cached": 0, "unparsable": 0,
            "skipped_offline": 0}
    n = 0
    for r in rows:
        if n >= max_calls:
            break
        if tasks and r.get("task") not in tasks:
            continue
        tiers = r.get("tiers") or {}
        if mode == "all":
            targets = [t for t in TIER_ORDER if (tiers.get(t) or {}).get("content", "").strip()]
        else:
            tops = [t for t in TIER_ORDER if (tiers.get(t) or {}).get("quality", 0) > 0]
            zeros = [t for t in TIER_ORDER
                     if (tiers.get(t) or {}).get("quality", 0) == 0 and not (tiers.get(t) or {}).get("error")]
            targets = zeros if (tops and zeros) else []
        for t in targets:
            if n >= max_calls:
                break
            content = (tiers.get(t) or {}).get("content", "")
            if not content.strip():
                continue
            messages = build_messages(r, content, max_chars)
            key = cache_key(messages)
            rec = cache.get(key) if cache else None
            if rec:
                meta["cached"] += 1
            elif offline:
                meta["skipped_offline"] += 1
                continue
            else:
                reply = client(messages)
                verdict = parse_verdict(reply)
                rec = {"verdict": verdict, "reply": reply}
                if cache:
                    cache.put(key, verdict, reply, getattr(client, "model", ""))
                meta["calls"] += 1
            n += 1
            if rec.get("verdict") is None:
                meta["unparsable"] += 1
                continue
            judged[r["id"]][t] = 1.0 if rec["verdict"] == "yes" else 0.0
    return dict(judged), meta
