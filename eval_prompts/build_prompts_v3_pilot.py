"""Build the eval-set v3 PILOT: 45 calibration items (15 factual / 15 reasoning / 15 code).

Why a pilot first (issue #3): the v2 set is saturated under three different
collections (local few-shot strict: floor 0.971, ceiling 0.995; T4 replication:
always-turbo 0.981 @ 0.7 s, oracle 1.000). Routing research needs a set where
the cheap tier genuinely fails sometimes and a larger tier succeeds. Collecting
180-240 items before checking that would waste hours of GPU/CPU time.

This pilot is a calibration instrument, not a benchmark:
  * 15 items per task, each in its own `group` (the unit the eventual v3
    group-aware split must keep together);
  * factual items are less one-token-recall (multiplication, prime/sqrt/binary
    arithmetic, a derivative, less-common symbols/terms);
  * reasoning items need two or more steps (compound percentages, work rates,
    inclusion-exclusion, falling-then-rising prices, probabilities);
  * code items carry 6-8 unit tests aimed at edge cases a naive implementation
    gets wrong (empty inputs, zeros, negatives, duplicates, k > len, ...),
    with expected values derived by executing the reference solution.

Calibration target (see analysis/pilot_calibration.py): a slice is only useful
for routing if the cheapest tier is at most ~0.85 and the best tier at least
~0.90, with a per-slice oracle gap worth capturing. Slices that saturate here
must be made harder before any full collection.

Writes eval_prompts/prompts_v3_pilot.jsonl:
  {id, task, prompt, reference, split="pilot", key, group, family, [fn, tests]}
Usage:
  python eval_prompts/build_prompts_v3_pilot.py [--out PATH] [--self-test]
"""
import argparse, importlib.util, json, pathlib, random, sys

BASE = pathlib.Path(__file__).parent.parent
OUT = pathlib.Path(__file__).parent / "prompts_v3_pilot.jsonl"
SEED = 31

_spec = importlib.util.spec_from_file_location(
    "build_prompts_v2", pathlib.Path(__file__).parent / "build_prompts_v2.py")
_bp2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bp2)
_run_ref = _bp2._run_ref

# (question, gold, family)
FACTUAL = [
    ("What is the derivative of x^3 with respect to x, evaluated at x = 2?", "12", "calculus_eval"),
    ("What is 37 * 48?", "1776", "multiplication"),
    ("What is the largest prime number less than 100?", "97", "prime_below"),
    ("What is the square root of 2025?", "45", "sqrt_perfect"),
    ("In binary, what is 101101 + 111, expressed as a decimal number?", "52", "binary_add"),
    ("What is the mean of the numbers 14, 27, 31 and 48?", "30", "mean4"),
    ("What is 15% of 260, plus 17?", "56", "percent_plus"),
    ("How many minutes are there in 3.75 hours?", "225", "hours_minutes"),
    ("In computing, what does the acronym DRAM stand for?", "Dynamic random-access memory", "acronym_dram"),
    ("What is the SI unit of electric charge?", "Coulomb", "si_unit_charge"),
    ("Which scientist formulated the three laws of planetary motion?", "Johannes Kepler", "kepler_laws"),
    ("What is the chemical formula of common table salt?", "NaCl", "nacl_formula"),
    ("Which protocol operates at the network layer as the basis of IP addressing?", "Internet Protocol", "network_layer"),
    ("Which blood cells carry oxygen around the body?", "Red blood cells", "oxygen_cells"),
    ("What is the chemical symbol for tungsten?", "W", "tungsten_symbol"),
]

# (question, gold, family) - all need >= 2 steps; gold answers are checked by hand
REASON = [
    ("A jacket priced at $240 is discounted by 25%, and then 8% tax is added to the discounted price. What is the final price in dollars?", "194.4", "discount_then_tax"),
    ("Five workers paint 12 rooms in 4 days, all working at the same rate. How many days would 8 workers need to paint the same 12 rooms?", "2.5", "work_rate_rooms"),
    ("A tank starts empty. Water flows in at 45 litres per minute and out at 15 litres per minute. The tank holds 900 litres. How many minutes does it take to fill?", "30", "tank_net_rate"),
    ("In a group, 2/3 of the people speak Spanish, and 1/4 of those also speak French. What fraction of the whole group speaks both?", "1/6", "fraction_of_fraction"),
    ("A cyclist rides 18 km in the first hour. Her speed then increases by 20% for the next 30 minutes. How many kilometres does she ride in total?", "28.8", "speed_increase"),
    ("Three consecutive integers add up to 87. What is the largest of the three integers?", "30", "consecutive_sum"),
    ("A rectangle's length is 3 more than twice its width, and its perimeter is 54. What is its width?", "8", "rectangle_twice_plus"),
    ("Eight machines make 24 parts in 6 hours. Working at the same per-machine rate, how many parts do 12 machines make in 4 hours?", "24", "machine_hours"),
    ("A book has 320 pages. After reading 18 pages a day for 5 days, the reader covers the remaining pages evenly over 10 days. How many pages a day is that?", "23", "pages_remaining"),
    ("Two trains are 260 km apart and travel towards each other at 70 km/h and 60 km/h. How many hours until they meet?", "2", "trains_meet"),
    ("A price of $200 rises by 10% and then falls by 10%. What is the final price in dollars?", "198", "rise_then_fall"),
    ("A bag contains 5 red, 7 blue and 8 green marbles. Two marbles are drawn without replacement. What is the probability that both are blue? Give the answer as a fraction.", "21/190", "prob_both_blue"),
    ("A clock gains 4 minutes every hour. Starting from the correct time, after how many hours will it be exactly one hour fast?", "15", "clock_gains_hour"),
    ("What is the sum of the first 30 positive odd integers?", "900", "sum_first_odds"),
    ("A 13 metre ladder leans against a wall with its foot 5 metres from the base of the wall. How high up the wall does the top of the ladder reach, in metres?", "12", "ladder_pythagoras"),
]

# (prompt, fn, reference, [arg tuples]) - 6-8 tests each, edge cases included
CODE = [
    ("Write a Python function count_non_overlapping(s, sub) that counts the non-overlapping occurrences of sub in s, scanning left to right. An empty sub counts as 0. Output code only.",
     "count_non_overlapping",
     "def count_non_overlapping(s, sub):\n    if not sub:\n        return 0\n    count, start = 0, 0\n    while True:\n        idx = s.find(sub, start)\n        if idx < 0:\n            return count\n        count += 1\n        start = idx + len(sub)",
     [("aaaa", "aa"), ("aaa", "aa"), ("abcabc", "abc"), ("", "a"), ("xyz", "q"), ("aaaa", "aaa"), ("hello", ""), ("mississippi", "issi")]),
    ("Write a Python function median_low(nums) that returns the lower median of nums (the middle value of the sorted list, or the smaller of the two middle values), or None for an empty list. Output code only.",
     "median_low",
     "def median_low(nums):\n    if not nums:\n        return None\n    s = sorted(nums)\n    return s[(len(s) - 1) // 2]",
     [([],), ([5],), ([3, 1, 2],), ([4, 1, 3, 2],), ([-5, 0, -10],), ([7, 7, 7],), ([10, -3],)]),
    ("Write a Python function sum_proper_divisors(n) that returns the sum of the positive divisors of n that are strictly less than n. For n <= 1 it returns 0. Output code only.",
     "sum_proper_divisors",
     "def sum_proper_divisors(n):\n    if n <= 1:\n        return 0\n    total = 0\n    d = 1\n    while d * d <= n:\n        if n % d == 0:\n            total += d\n            other = n // d\n            if other != d and other != n:\n                total += other\n        d += 1\n    return total",
     [(0,), (1,), (2,), (6,), (12,), (13,), (28,), (36,)]),
    ("Write a Python function is_power_of_two(n) that returns True if n is a positive power of two (including 1), and False otherwise. Zero and negative numbers are False. Output code only.",
     "is_power_of_two",
     "def is_power_of_two(n):\n    return n > 0 and (n & (n - 1)) == 0",
     [(1,), (2,), (3,), (0,), (-8,), (1024,), (1023,), (6,)]),
    ("Write a Python function collapse_whitespace(s) that replaces every run of whitespace in s with a single space and strips leading and trailing whitespace. Output code only.",
     "collapse_whitespace",
     "def collapse_whitespace(s):\n    return ' '.join(s.split())",
     [("  a  b  ",), ("a\tb\nc",), ("",), ("   ",), ("one",), ("  leading and  trailing  ",), ("a b",)]),
    ("Write a Python function longest_run(s) that returns the length of the longest run of consecutive equal characters in s, or 0 for an empty string. Output code only.",
     "longest_run",
     "def longest_run(s):\n    best, cur = 0, 0\n    prev = None\n    for ch in s:\n        cur = cur + 1 if ch == prev else 1\n        prev = ch\n        if cur > best:\n            best = cur\n    return best",
     [("",), ("a",), ("aabbbcc",), ("abba",), ("aaaa",), ("abc",), ("aaabaaa",)]),
    ("Write a Python function first_unique_word(text) that returns the first word (in order of appearance) that occurs exactly once in text, comparing words case-insensitively but returning the word as it first appears. Words are split on whitespace. It returns an empty string if there is no such word. Output code only.",
     "first_unique_word",
     "def first_unique_word(text):\n    words = text.split()\n    counts = {}\n    for w in words:\n        counts[w.lower()] = counts.get(w.lower(), 0) + 1\n    for w in words:\n        if counts[w.lower()] == 1:\n            return w\n    return ''",
     [("one two two three",), ("Apple apple banana",), ("x x y y",), ("",), ("Dog cat dog bird",), ("a b c a b c d",)]),
    ("Write a Python function has_common_factor(a, b) that returns True if a and b share a common factor greater than 1 (their greatest common divisor is greater than 1). Output code only.",
     "has_common_factor",
     "import math\ndef has_common_factor(a, b):\n    return math.gcd(a, b) > 1",
     [(12, 18), (7, 13), (0, 5), (0, 0), (-6, 9), (1, 100), (17, 34)]),
    ("Write a Python function count_words_with_vowel(s) that returns how many whitespace-separated words in s contain at least one vowel (a, e, i, o, u, case-insensitive). Output code only.",
     "count_words_with_vowel",
     "def count_words_with_vowel(s):\n    total = 0\n    for w in s.split():\n        if any(ch.lower() in 'aeiou' for ch in w):\n            total += 1\n    return total",
     [("",), ("xyz",), ("hello world",), ("AEI bcd ou",), ("rhythm",), ("a bb ccc dddd e",), ("  spaced   out  ",)]),
    ("Write a Python function rotate_right(lst, k) that returns a new list rotated right by k positions. k is a non-negative integer and may be larger than the length of the list. Output code only.",
     "rotate_right",
     "def rotate_right(lst, k):\n    if not lst:\n        return []\n    k = k % len(lst)\n    if k == 0:\n        return list(lst)\n    return lst[-k:] + lst[:-k]",
     [([1, 2, 3], 1), ([1, 2, 3], 0), ([1, 2, 3], 3), ([1, 2, 3], 4), ([], 5), ([1], 7), ([1, 2, 3, 4, 5], 2)]),
    ("Write a Python function second_smallest_distinct(nums) that returns the second smallest distinct value in nums, or None if there are fewer than two distinct values. Output code only.",
     "second_smallest_distinct",
     "def second_smallest_distinct(nums):\n    u = sorted(set(nums))\n    return u[1] if len(u) > 1 else None",
     [([],), ([5],), ([5, 5, 5],), ([3, 1, 2],), ([-1, -5, 0],), ([10, 10, 20, 20],), ([2, 1],)]),
    ("Write a Python function strip_chars(s, chars) that removes any leading and trailing characters of s that appear in the string chars (like str.strip with an argument), except that an empty chars leaves s unchanged. Output code only.",
     "strip_chars",
     "def strip_chars(s, chars):\n    if not chars:\n        return s\n    return s.strip(chars)",
     [("xxhixx", "x"), ("abca", "ac"), ("", "x"), ("aaa", "a"), ("xyx", ""), ("--hello--", "-"), ("abc", "z")]),
    ("Write a Python function product_except_self(nums) that returns a list where entry i is the product of all elements of nums except nums[i]. len(nums) >= 2 is guaranteed. Output code only.",
     "product_except_self",
     "def product_except_self(nums):\n    out = []\n    for i in range(len(nums)):\n        p = 1\n        for j, v in enumerate(nums):\n            if j != i:\n                p *= v\n        out.append(p)\n    return out",
     [([1, 2, 3, 4],), ([0, 2, 3],), ([-1, 2, -3],), ([5, 5],), ([2, 0, 4],), ([-2, -2],)]),
    ("Write a Python function run_length_encode(s) that returns a list of [character, count] pairs encoding consecutive runs of equal characters in s, in order. An empty string gives an empty list. Output code only.",
     "run_length_encode",
     "def run_length_encode(s):\n    out = []\n    for ch in s:\n        if out and out[-1][0] == ch:\n            out[-1][1] += 1\n        else:\n            out.append([ch, 1])\n    return out",
     [("",), ("a",), ("aaabbc",), ("abc",), ("aaaa",), ("aabbaa",)]),
    ("Write a Python function simplify_fraction(num, den) that returns [numerator, denominator] for num/den reduced to lowest terms, with a positive denominator. den is never 0. A zero numerator gives [0, 1]. Output code only.",
     "simplify_fraction",
     "import math\ndef simplify_fraction(num, den):\n    if num == 0:\n        return [0, 1]\n    g = math.gcd(num, den)\n    num //= g\n    den //= g\n    if den < 0:\n        num, den = -num, -den\n    return [num, den]",
     [(2, 4), (-2, 4), (2, -4), (-2, -4), (0, 9), (7, 7), (6, 3), (5, 7)]),
]


def build():
    rows = []
    for i, (q, a, fam) in enumerate(FACTUAL):
        rows.append({"task": "factual_qa", "prompt": q, "reference": a,
                     "key": f"pf{i:02d}", "family": fam, "group": fam})
    for i, (q, fn, ref, cases) in enumerate(CODE):
        vals = _run_ref(ref, fn, cases)
        tests = [{"args": list(c), "expected": v} for c, v in zip(cases, vals)]
        rows.append({"task": "code_gen", "prompt": q, "reference": ref, "fn": fn,
                     "tests": tests, "key": f"pc{i:02d}",
                     "family": fn, "group": fn})
    for i, (q, a, fam) in enumerate(REASON):
        prompt = (q + " Show your reasoning briefly (at most three short sentences) "
                      "and end with a final line of the form 'Answer: <value>'.")
        rows.append({"task": "reasoning", "prompt": prompt, "reference": a,
                     "key": f"pr{i:02d}", "family": fam, "group": fam})
    rng = random.Random(SEED)
    rng.shuffle(rows)
    out = []
    for i, r in enumerate(rows):
        r = dict(r)
        r["split"] = "pilot"
        r["id"] = f"v3pilot_{i:03d}_{r['task']}"
        out.append(r)
    return out


def self_test(rows):
    problems = []
    counts = {t: sum(1 for r in rows if r["task"] == t)
              for t in ("factual_qa", "code_gen", "reasoning")}
    if counts != {"factual_qa": 15, "code_gen": 15, "reasoning": 15}:
        problems.append(f"per-task counts wrong: {counts}")
    for r in rows:
        if not r.get("prompt", "").strip():
            problems.append(f"{r['id']} empty prompt")
        if r["task"] in ("factual_qa", "reasoning") and not str(r.get("reference", "")).strip():
            problems.append(f"{r['id']} empty gold answer")
        if r["task"] == "code_gen" and len(r.get("tests", [])) < 6:
            problems.append(f"{r['id']} has fewer than 6 unit tests")
    for r in [x for x in rows if x["task"] == "code_gen"]:
        vals = _run_ref(r["reference"], r["fn"], [t["args"] for t in r["tests"]])
        for t, v in zip(r["tests"], vals):
            if v != t["expected"]:
                problems.append(f"{r['id']} expected {t['expected']!r} != reference {v!r}")
    prompts = [r["prompt"] for r in rows]
    if len(set(prompts)) != len(prompts):
        problems.append("duplicate prompts")
    if len({r["group"] for r in rows}) != len(rows):
        problems.append("groups are not unique")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--self-test", action="store_true", help="validate gold data and exit")
    args = ap.parse_args()
    rows = build()
    problems = self_test(rows)
    if problems:
        print("SELF-TEST FAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    if args.self_test:
        print(f"self-test OK ({len(rows)} items)")
        return
    pathlib.Path(args.out).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} pilot items -> {args.out}")


if __name__ == "__main__":
    main()
