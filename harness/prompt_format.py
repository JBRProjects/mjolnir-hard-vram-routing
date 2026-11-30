"""Prompt framing for the MJØLNIR tiers.

Why this module exists
----------------------
The tiers are served through the raw ``/completion`` endpoint and behave like
base-style text continuers: a bare question is continued as text rather than
answered. In the cycle-2 collection (``harness/oracle_v2.jsonl``) that produced

  * vector inventing follow-up Q&A after the first sentence, and
  * ultra emitting multiple-choice quizzes / repeating the worked solution,

which the lenient scorer then partly credited via gold-in-text fallbacks. The
server's ``/v1/chat/completions`` endpoint does not apply a chat template (a
system message is silently ignored), so a system prompt cannot fix this.

The fix is generation-side: wrap each task prompt in a two-example frame that
shows the required answer shape, and stop generation at the turn-end tokens and
at the next invented question. This makes the models answer in a single short
span without changing the scoring code. The frame is deliberately small (two
examples) because these are small models and a long instruction is itself
continued as text.

Cycle-2 data is kept as ``framing="raw"``; the first framed collection is
``"fewshot"``. ``"fewshot2"`` strengthens the reasoning frame after an audit
found ultra emitting ``Answer:`` before a long ``<think>`` block and then
truncating before its actual answer. It is a distinct mode so the earlier data
stays exactly reproducible.
"""

# Turn-end tokens and the start of the next invented turn. Truncating here is
# safe: the answer is always produced before the model starts a new question.
COMMON_STOP = [
    "<|endoftext|>", "</s>", "<|im_end|>", "<|eot_id|>",
    "\nHuman:", "\nUser:", "\nAssistant:", "\nQ:", "\nQuestion:", "\nProblem:",
]

# Worked examples are part of the prompt, so they must NEVER be eval items.
# Kept explicit so the unit test can check them against prompts_v2.jsonl.
EXAMPLE_QUESTIONS = [
    "What is the capital of France?",
    "What gas do plants absorb during photosynthesis?",
    "A pen costs 2 dollars. How much do 5 pens cost?",
    "If 3x + 5 = 20, what is x?",
    "Write a Python function first_word(text) that returns the first "
    "whitespace-separated word, or an empty string.",
    "Write a Python function sum_positive(nums) that returns the sum of the "
    "positive numbers in nums.",
]

FACTUAL_TMPL = (
    "Answer each question with a single short phrase. "
    "Do not write options, follow-up questions, or extra examples.\n\n"
    "Question: What is the capital of France?\n"
    "Answer: Paris\n\n"
    "Question: What gas do plants absorb during photosynthesis?\n"
    "Answer: Carbon dioxide\n\n"
    "Question: {q}\n"
    "Answer:"
)

REASON_TMPL = (
    "Solve each problem. Show at most three short sentences of work, then a final "
    "line 'Answer: <value>'. Do not write options or new problems.\n\n"
    "Problem: A pen costs 2 dollars. How much do 5 pens cost?\n"
    "Work: 5 pens at 2 dollars each is 5 * 2 = 10 dollars.\n"
    "Answer: 10\n\n"
    "Problem: {q}\n"
    "Work:"
)

CODE_TMPL = (
    "Write the requested Python function in a single fenced code block. "
    "Do not add tests, example calls, or explanations.\n\n"
    "Request: Write a Python function first_word(text) that returns the first "
    "whitespace-separated word, or an empty string.\n"
    "Code:\n"
    "```python\n"
    "def first_word(text):\n"
    "    parts = text.split()\n"
    "    return parts[0] if parts else \"\"\n"
    "```\n\n"
    "Request: Write a Python function sum_positive(nums) that returns the sum of "
    "the positive numbers in nums.\n"
    "Code:\n"
    "```python\n"
    "def sum_positive(nums):\n"
    "    total = 0\n"
    "    for n in nums:\n"
    "        if n > 0:\n"
    "            total += n\n"
    "    return total\n"
    "```\n\n"
    "Request: {q}\n"
    "Code:\n"
    "```python\n"
)

REASON_TMPL_V2 = (
    "Solve each problem. Write at most three short sentences of work, then a "
    "final line 'Answer: <value>'. Start with the work. Never write <think>. "
    "Never write 'Answer:' before the work. Do not write options, new problems "
    "or markdown headings.\n\n"
    "Problem: A pen costs 2 dollars. How much do 5 pens cost?\n"
    "Work: 5 pens at 2 dollars each is 5 * 2 = 10 dollars.\n"
    "Answer: 10\n\n"
    "Problem: If 3x + 5 = 20, what is x?\n"
    "Work: Subtract 5 from both sides: 3x = 15, so x = 5.\n"
    "Answer: 5\n\n"
    "Problem: {q}\n"
    "Work:"
)

CODE_TMPL_V2 = (
    "Write the requested Python function in a single fenced code block. Finish "
    "the entire function before closing the fence. Do not add tests, example "
    "calls, explanations or a <think> block.\n\n"
    "Request: Write a Python function first_word(text) that returns the first "
    "whitespace-separated word, or an empty string.\nCode:\n```python\n"
    "def first_word(text):\n    parts = text.split()\n"
    "    return parts[0] if parts else \"\"\n```\n\n"
    "Request: Write a Python function sum_positive(nums) that returns the sum of "
    "the positive numbers in nums.\nCode:\n```python\n"
    "def sum_positive(nums):\n    total = 0\n    for n in nums:\n"
    "        if n > 0:\n            total += n\n    return total\n```\n\n"
    "Request: {q}\nCode:\n```python\n"
)

_V2_STOP_EXTRA = ["\nProblem:", "\nRequest:", "**Question:", "**Answer:"]

# Uniform native-style prompt for the matched-budget comparison. Every tier
# receives exactly the same markers and the same 2048-token budget, so a model
# that thinks longer is not penalised for its thinking style.
CHATML_TMPL = "<|im_start|>user\n{q}\n<|im_end|>\n<|im_start|>assistant\n"
CHATML_STOP = ["<|im_end|>", "<|endoftext|>", "</s>"]

# Qwen3.5's own chat template disables reasoning by emitting an empty,
# already-closed <think> block after the assistant turn marker. Reproducing
# that exact prefix is a template-level signal, unlike a prose instruction.
NOTHINK_TMPL = ("<|im_start|>user\n{q}\n<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")
NOTHINK_STOP = ["<|im_end|>", "<|endoftext|>", "\nProblem:", "\nQuestion:"]

_TEMPLATES = {
    "factual_qa": FACTUAL_TMPL,
    "reasoning": REASON_TMPL,
    "code_gen": CODE_TMPL,
}

_TEMPLATES_V2 = {
    "factual_qa": FACTUAL_TMPL,
    "reasoning": REASON_TMPL_V2,
    "code_gen": CODE_TMPL_V2,
}


def format_prompt(row, framing="fewshot"):
    """Return ``(prompt, stop)`` for one eval row.

    ``framing="raw"`` reproduces the cycle-2 collection exactly (bare prompt, no
    stop sequences). ``framing="fewshot"`` wraps the prompt in the task frame and
    returns the stop list to send with the request; ``framing="fewshot2"`` uses
    the strengthened reasoning/code frame and extra stops.
    """
    prompt = row.get("prompt", "")
    if framing == "raw":
        return prompt, []
    if framing == "chatml":
        return CHATML_TMPL.replace("{q}", prompt), list(CHATML_STOP)
    if framing == "nothink":
        return NOTHINK_TMPL.replace("{q}", prompt), list(NOTHINK_STOP)
    task = row.get("task", "")
    tmpl = (_TEMPLATES_V2 if framing == "fewshot2" else _TEMPLATES).get(task)
    if tmpl is None:
        return prompt, []
    # str.replace, not str.format: eval prompts contain braces (code samples).
    text = tmpl.replace("{q}", prompt)
    stop = list(COMMON_STOP)
    if framing == "fewshot2":
        stop.extend(_V2_STOP_EXTRA)
    if task == "code_gen":
        stop.append("```")   # the opening fence is in the frame; stop at the close
    return text, stop
