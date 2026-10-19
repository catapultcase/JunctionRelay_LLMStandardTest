#!/usr/bin/env python3
"""MATH-500 against the fleet - a benchmark that is actually hard.

    python3 math500.py --target cheyenne --models <id> [--limit 100] [--dry-run]
    python3 math500.py --target claude   --models claude-opus-5

⛔ WHY THIS EXISTS. The house reasoning suite scored a local 35B 16/16 and
Claude 15/16. A suite everything passes measures nothing: it cannot rank the
fleet, and it cannot tell you what a bigger box bought (Jon, 2026-08-28).
MATH-500 is graded on an EXACT final answer, so nothing here is a matter of
opinion and no model grades another - the house rule holds.

⛔ COLUMNS ARE DIFFICULTY LEVELS, 1-5, not topics. Where a model stops coping
is the interesting number; an aggregate hides it, and level 5 is where a local
model and a frontier model actually separate.

The set is fetched over plain HTTP from the HuggingFace datasets server and
cached under data/. No SDK, no `datasets` package - this repo stays runnable
with a stock Python.
"""
import argparse, json, os, re, sys, urllib.parse, urllib.request

# The shared kit (the sibling JunctionRelay_LLMSuiteKit checkout, or JR_SUITEKIT names it).
sys.path.insert(0, os.environ.get("JR_SUITEKIT")
                or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "JunctionRelay_LLMSuiteKit"))
import jrsuite                                                       # noqa: E402  posting to JR
from labtargets import (TARGETS, MAX_TOKENS, GENEROUS_TOKENS,        # noqa: E402  this lab's boxes
                        ask_target, runtime_facts, catalog_name)

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "math500.json")
SOURCE = "LLMAgentTest math500.py"
SUITE = "MATH-500"

# ⛔ Bump when a change could move a score - see the suite_version rule in JunctionRelay_LLMSuiteKit/jrsuite.py.
#   1  INVALID: the grader failed correct answers for its own gaps - a
#      leading "x \\in", LaTeX thin spaces, and \\dfrac/\\tfrac unhandled.
#   2  INVALID: the sample was stratified by level but not by SUBJECT, so it
#      drew only algebra - the easiest of the seven - and read as saturated.
#   3  INVALID: the grader still failed correct answers - "180^\\circ" against
#      "180", and "\\frac14" against "\\frac{1}{4}".
#   4  INVALID: still failed correct answers - an unordered root set written
#      the other way round, and a thousands separator.
#   5  INVALID: metric was "level_N" while suite_columns declared "level_N",
#      so the page drew ten columns - 1..5 with values, LEVEL 1..5 untested.
#   6  metric is "math_level_N": the family is "math", the column "level_N",
#      and the declared columns match what is posted.
SUITE_VERSION = "7"
SUITE_NAME = 'JR MATH-500'             # JR shows the suite by its own words (BENCHMARK-CONTRACT.md)
FAMILY = "math"
SUITE_DESCRIPTION = 'Competition maths, 500 problems across five difficulty levels. Scored on the final answer only.'

def _suite(columns):
    """This suite as it describes itself to JR, with the columns this run covers."""
    return jrsuite.Suite(key=SUITE, name=SUITE_NAME, version=SUITE_VERSION, family=FAMILY,
                         description=SUITE_DESCRIPTION, source=SOURCE, columns=columns)

DATASET = "HuggingFaceH4/MATH-500"
ROWS_URL = ("https://datasets-server.huggingface.co/rows"
            "?dataset={ds}&config=default&split=test&offset={off}&length={n}")

INSTRUCTION = ("Solve the problem. Reason as much as you need to, then give the "
               "final answer on its own last line as \\boxed{ANSWER}.")


def fetch(limit=None):
    """The problems, cached. One download, then it is a local file forever."""
    if os.path.exists(CACHE):
        rows = json.load(open(CACHE))
    else:
        rows, off = [], 0
        while off < 500:
            url = ROWS_URL.format(ds=urllib.parse.quote(DATASET, safe=""), off=off, n=100)
            with urllib.request.urlopen(url, timeout=120) as r:
                batch = json.loads(r.read().decode())["rows"]
            if not batch:
                break
            rows += [b["row"] for b in batch]
            off += len(batch)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(rows, open(CACHE, "w"))
        print(f"  cached {len(rows)} problems -> {CACHE}")
    rows.sort(key=lambda r: r["unique_id"])         # deterministic, so runs compare
    if limit:
        # ⛔ STRATIFY BY LEVEL *AND* SUBJECT. Levels alone is not enough and the
        # failure is silent: unique_id sorts alphabetically, "algebra" comes
        # first, so taking the first N of each level drew 50 problems that were
        # ALL algebra - the easiest of the seven subjects. Opus scored 50/50 and
        # the set looked saturated when it had simply never been asked a
        # precalculus question (2026-08-29).
        #
        # Round-robin the subjects inside each level, so a sample is a small
        # copy of the set rather than a corner of it.
        buckets = {}
        for r in rows:
            buckets.setdefault((r["level"], r["subject"]), []).append(r)
        levels = sorted({l for l, _ in buckets})
        per_level = max(1, limit // max(1, len(levels)))
        out = []
        for lvl in levels:
            subs = sorted(s for l, s in buckets if l == lvl)
            picked, i = [], 0
            while len(picked) < per_level and any(buckets[(lvl, s)] for s in subs):
                s_ = subs[i % len(subs)]
                if buckets[(lvl, s_)]:
                    picked.append(buckets[(lvl, s_)].pop(0))
                i += 1
            out += picked
        rows = out
    return rows


# ── Grading ──────────────────────────────────────────────────────────────────
# ⛔ MECHANICAL ONLY. Normalise both sides the same way and compare strings. No
# model is asked whether an answer is close enough; a near miss is a miss.
def boxed(text):
    """The last \\boxed{...} in the answer, brace-matched (they nest)."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
        k += 1
    return None


def norm(a):
    """⛔ A STRICT GRADER FAILS THE MODEL FOR ITS OWN GAPS. Both of the first two
    'wrong' answers this suite produced were correct: '[-2,7]' against a
    reference of 'x \\in [-2,7]', and a thin space '\\ ' left behind as a stray
    backslash. Marking those wrong is the same class of error as the token
    ceiling - the harness scoring itself and blaming the model.

    So: strip LaTeX spacing of every flavour, and drop a leading 'x =' or
    'x \\in', which names the variable rather than answering anything.
    """
    if a is None:
        return None
    a = a.strip()
    for tok in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ",
                "\\quad", "\\qquad", "$"):
        a = a.replace(tok, "")
    a = a.replace(" ", "")
    # ⛔ \dfrac AND \tfrac ARE \frac. They pick the display size, not the value,
    # and three of opus's five "wrong" answers were only ever this. Normalise
    # them BEFORE anything else looks at a fraction.
    a = a.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    a = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", a)      # \frac14 -> \frac{1}{4}
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    a = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", a)
    a = re.sub(r"^[a-zA-Z]\\in", "", a)             # "x \in [-2,7]" -> "[-2,7]"
    a = re.sub(r"^[a-zA-Z]=", "", a)                # "x=3" -> "3"
    # ⛔ DEGREES AND SHORTHAND FRACTIONS. "180^\circ" against a model's "180",
    # and "\frac14" - LaTeX's brace-free shorthand - against "\frac{1}{4}",
    # were both scored wrong. Two more of the grader's own gaps, on level ONE
    # problems that opus and a local 35B failed identically, which is the
    # signature of a harness fault rather than a model one.
    for deg in ("^{\\circ}", "^\\circ", "\\circ", "\u00b0"):
        a = a.replace(deg, "")

    # Mixed fraction forms: \frac{270}7 and \frac2{7} are both \frac{a}{b}.
    a = re.sub(r"\\frac\{([^{}]+)\}(\d)", r"\\frac{\1}{\2}", a)
    a = re.sub(r"\\frac(\d)\{([^{}]+)\}", r"\\frac{\1}{\2}", a)
    a = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", a)
    # A trailing unit is not part of the value: "270/7degrees" == "270/7".
    a = re.sub(r"(degrees?|units?|inches|inch|feet|ft|cm|mm|km)$", "", a)
    a = a.rstrip(".").replace("\\%", "").rstrip("%")
    # ⛔ 10,080 IS 10080. A thousands separator is punctuation, not an answer.
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", a):
        a = a.replace(",", "")
    # ⛔ A COMMA-SEPARATED SET IS UNORDERED: the roots {1,-2} and {-2,1} are the
    # same answer, and opus was marked wrong for writing them the other way
    # round. Brackets and parens are excluded deliberately - an interval
    # [-2,7] and a coordinate (3,4) ARE ordered, and sorting them would turn a
    # correct grader into a wrong one in the opposite direction.
    if "," in a and not re.search(r"[\[\]()]", a):
        parts = [x for x in a.split(",") if x]
        if len(parts) > 1:
            a = ",".join(sorted(parts))
    if re.fullmatch(r"-?\d+\.0+", a):               # 7.0 and 7 are the same answer
        a = a.split(".")[0]
    return a.lower()


def grade(answer_text, expected):
    got = norm(boxed(answer_text) or answer_text.strip().split("\n")[-1])
    return got == norm(expected), got


def main():
    jrsuite.load_dotenv(os.path.join(HERE, ".env"))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, choices=sorted(TARGETS))
    ap.add_argument("--models", required=True, help="comma-separated serving ids")
    ap.add_argument("--limit", type=int, default=100,
                    help="problems, stratified across levels (default 100; 0 = all 500)")
    # Posting is ON by default, as every suite here (Jon, 2026-10-10); --dry-run posts nothing.
    ap.add_argument("--post", action="store_true", help="(default; kept so old commands still run)")
    ap.add_argument("--dry-run", action="store_true", help="measure only, post nothing")
    args = ap.parse_args()

    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    problems = fetch(args.limit or None)
    levels = sorted({p["level"] for p in problems})
    print(f"{len(problems)} problem(s), levels {levels}")

    t = TARGETS[args.target]
    mcp = jrsuite.connect("LLMStandardTest") if not args.dry_run else None
    local = t.get("kind", "openai_local") == "openai_local"

    for model in args.models.split(","):
        model = model.strip()
        where = t["machine"] or f"{t.get('kind', 'api')} API"
        print(f"\n=== model: {model}  ({where}) ===")
        facts = runtime_facts(t["api"], model) if (mcp and local) else {}

        # ⛔ KEEP THE TRANSCRIPTS. Every failure this suite has reported so far
        # turned out to be the GRADER, not the model - five separate
        # normalisation gaps - and each was found by reading what the model
        # actually wrote. A score with no transcript cannot be checked, only
        # believed, and this harness has not earned that.
        tally, fails, errors, refused, transcripts = {}, [], [], [], []
        for n, p in enumerate(problems, 1):
            msgs = [{"role": "user", "content": f"{p['problem']}\n\n{INSTRUCTION}"}]
            try:
                msg = ask_target(t, model, msgs, None, MAX_TOKENS)
            except Exception as e:
                # ⛔ SAY SO IMMEDIATELY - a silent error looks like a hang.
                errors.append(f"{p['unique_id']}: {str(e)[:120]}")
                print(f"  ! [{n}/{len(problems)}] {p['unique_id']}: {str(e)[:100]}")
                continue
            text = msg.get("content") or ""
            # The same two non-answers the reasoning suite refuses to score.
            fr = msg.get("finish_reason")
            # A refusal is the model's behaviour: counted, excluded, not fatal.
            if fr == "refusal":
                refused.append(p["unique_id"])
                print(f"  – [{n}/{len(problems)}] {p['unique_id']}: declined, excluded")
                continue
            # See GENEROUS_TOKENS: below it we starved the model, at or
            # above it the model failed to terminate and that is a wrong answer.
            if fr in ("length", "max_tokens") and MAX_TOKENS < GENEROUS_TOKENS:
                errors.append(f"{p['unique_id']}: {fr} - the case did not run")
                print(f"  ! [{n}/{len(problems)}] {p['unique_id']}: {fr}")
                continue
            ok, got = grade(text, p["answer"])
            if fr in ("length", "max_tokens"):
                ok, got = False, f"no answer within {MAX_TOKENS} tokens"
            transcripts.append({"case": p["unique_id"], "level": p["level"],
                                "subject": p.get("subject"), "ok": ok,
                                "got": got, "wanted": norm(p["answer"]),
                                "answer": text[-2000:]})
            tally.setdefault(p["level"], []).append(ok)
            if not ok:
                fails.append({"case": p["unique_id"], "why": f"got {got!r}, wanted {norm(p['answer'])!r}"})
            print(f"  {'✓' if ok else '✗'} [{n}/{len(problems)}] L{p['level']} {p['unique_id']}")

        for lvl in sorted(tally):
            v = tally[lvl]
            print(f"  level_{lvl}: {100.0 * sum(v) / len(v):.1f}% ({sum(v)}/{len(v)})")

        out = os.path.join(HERE, "results",
                           f"math500_{args.target}_{model}_{stamp}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump({"model": model, "machine": t.get("machine"),
                   "suite_version": SUITE_VERSION, "cases": transcripts},
                  open(out, "w"), indent=2, default=str)
        print(f"  transcripts -> {out}")

        if not mcp:
            continue
        # ⛔ A MODEL POSTS ONCE, COMPLETE, OR NOT AT ALL - jrsuite.submit's rule.
        if errors:
            print(f"  ⛔ {model} NOT POSTED - {len(errors)} problem(s) did not run:")
            for e in errors[:5]:
                print(f"       {e}")
            continue

        # ⛔ THE METRIC IS <family>_<column>, AND suite_columns HOLDS THE COLUMN.
        # Posting metric "level_1" while declaring "level_1" put TEN columns on
        # the page: the reader saw 1..5 with values beside LEVEL 1..5 all
        # "untested", and a PARTIAL warning on a complete run. The family here
        # is "math", so the column is "level_1" and both sides agree.
        all_cols = [f"level_{l}" for l in levels]
        payloads = []
        for lvl in sorted(tally):
            v = tally[lvl]
            run = {"refused": len(refused) or None}
            run.update({"llama_swap_name": model} if local
                       else {"provider": t.get("kind"), "hosted_model": model})
            lf = [f for f in fails if f["case"] in
                  {p["unique_id"] for p in problems if p["level"] == lvl}]
            payloads.append(_suite([jrsuite.Column(c, f"Level {c.split('_')[1]}") for c in all_cols]).row(
                catalog_name(model), f"level_{lvl}", round(100.0 * sum(v) / len(v), 1),
                cases=len(v), failures=lf[:20], config=run,          # 20 is enough to see the shape
                notes=f"{sum(v)}/{len(v)} correct at level {lvl}",
                machine=t.get("machine"), **facts))

        bad = jrsuite.submit(mcp, payloads)
        if bad:
            print(f"  ⛔ {len(bad)} of {len(payloads)} row(s) NOT recorded:")
            for b in bad:
                print(f"       {b}")
        else:
            print(f"  ✓ posted and confirmed {len(payloads)} row(s) for {model}")


if __name__ == "__main__":
    main()
