#!/usr/bin/env python3
"""GPQA Diamond - graduate-level science, 198 questions, four choices.

    python3 gpqa.py --target claude-cli --models claude-opus-5 [--limit 60] [--dry-run]
    python3 gpqa.py --target cheyenne   --models <id>

⛔ WHY: the house reasoning suite is saturated - a local 35B ties Claude on it.
GPQA is not. Domain experts score around 65% and capable non-experts with a
search engine stay near 34%, which is the point of the set: it cannot be
answered by retrieval, only by understanding. A four-way choice also means
25% is the floor, so a model that has no idea reads as 25, not 0.

⛔ COLUMNS ARE DOMAINS - physics, chemistry, biology. An aggregate hides that a
model is strong in one science and lost in another, which is exactly the thing
worth knowing before pointing it at a real question.

⛔ CONTAMINATION IS A REAL CONSTRAINT HERE, NOT A FORMALITY. The set is gated
precisely so its questions stay out of training data and search indexes, and
this repo agreed to that to get access. Therefore:
  - data/ is gitignored; the cache never enters a commit.
  - the cached copy keeps ONLY the fields needed to ask and grade, and drops
    the canary string, explanations and validator columns.
  - a failure record carries the Record ID and the LETTERS chosen, never the
    question or the answer text - failures ride configJson into JunctionRelay
    and out to the cloud mirror, which would publish them.
Needs HF_TOKEN in .env (a Read token) and the access form accepted on the
dataset page.
"""
import argparse, json, os, random, re, urllib.parse, urllib.request

import sys
# The shared kit (the sibling JunctionRelay_LLMSuiteKit checkout, or JR_SUITEKIT names it).
sys.path.insert(0, os.environ.get("JR_SUITEKIT")
                or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "JunctionRelay_LLMSuiteKit"))
import jrsuite                                                       # noqa: E402  posting to JR
from labtargets import (TARGETS, MAX_TOKENS, GENEROUS_TOKENS,        # noqa: E402  this lab's boxes
                        ask_target, runtime_facts, catalog_name)

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "gpqa.json")
SOURCE = "LLMAgentTest gpqa.py"
SUITE = "GPQA-Diamond"

# ⛔ Bump when a change could move a score - see the suite_version rule in JunctionRelay_LLMSuiteKit/jrsuite.py.
#   1  198-question diamond set, options shuffled per record, letter match.
#      Metrics are gpqa_<domain>: <family>_<column>, as the contract says.
#   2  a model's refusal is excluded from the score and counted, not treated
#      as a broken run - otherwise Claude can never have a GPQA score.
#   3  the letter comes from the final "Answer: X" line (markdown stripped,
#      case-sensitive), falling back once to the last bare capital; the
#      transcript records which path was taken.
SUITE_VERSION = "3"
SUITE_NAME = 'JR GPQA Diamond'             # JR shows the suite by its own words (BENCHMARK-CONTRACT.md)
FAMILY = "gpqa"
SUITE_DESCRIPTION = 'Graduate-level science questions written to defeat search: biology, chemistry, physics. Multiple choice, scored on the letter.'

def _suite(columns):
    """This suite as it describes itself to JR, with the columns this run covers."""
    return jrsuite.Suite(key=SUITE, name=SUITE_NAME, version=SUITE_VERSION, family=FAMILY,
                         description=SUITE_DESCRIPTION, source=SOURCE, columns=columns)

DATASET, CONFIG = "Idavidrein/gpqa", "gpqa_diamond"
ROWS_URL = ("https://datasets-server.huggingface.co/rows"
            "?dataset={ds}&config={cfg}&split=train&offset={off}&length={n}")

KEEP = ("Record ID", "Question", "Correct Answer",
        "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3",
        "High-level domain")

INSTRUCTION = ("Answer with the single letter of the correct choice (A, B, C or D) "
               "on its own last line, in the form: Answer: X")


def fetch(limit=None):
    if os.path.exists(CACHE):
        rows = json.load(open(CACHE))
    else:
        tok = os.environ.get("HF_TOKEN")
        if not tok:
            raise SystemExit("HF_TOKEN is not set. GPQA is a gated dataset: accept the "
                             "access form at https://huggingface.co/datasets/Idavidrein/gpqa "
                             "and put a Read token in .env as HF_TOKEN.")
        rows, off = [], 0
        while True:
            url = ROWS_URL.format(ds=urllib.parse.quote(DATASET, safe=""),
                                  cfg=CONFIG, off=off, n=100)
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                batch = json.loads(r.read().decode())["rows"]
            if not batch:
                break
            # ⛔ Only what is needed to ask and grade. The canary string,
            # explanations and validator columns are deliberately dropped.
            rows += [{k: b["row"].get(k) for k in KEEP} for b in batch]
            off += len(batch)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(rows, open(CACHE, "w"))
        os.chmod(CACHE, 0o600)
        print(f"  cached {len(rows)} questions -> {CACHE}")
    rows.sort(key=lambda r: r["Record ID"])         # deterministic across runs
    if limit:
        by_dom, out = {}, []
        for r in rows:
            by_dom.setdefault(domain(r), []).append(r)
        per = max(1, limit // max(1, len(by_dom)))
        for d in sorted(by_dom):
            out += by_dom[d][:per]
        rows = out
    return rows


def domain(row):
    """A metric-safe column name: 'Physics (general)' -> 'physics'."""
    d = (row.get("High-level domain") or "other").strip().lower()
    d = re.sub(r"\(.*?\)", "", d).strip()
    return re.sub(r"[^a-z0-9]+", "_", d).strip("_") or "other"


def build(row):
    """⛔ SHUFFLE THE OPTIONS, SEEDED BY RECORD ID. The correct answer arrives
    in a fixed field, so an unshuffled set would put it in the same position
    every time and a model that always answers 'A' would score 100%."""
    opts = [row["Correct Answer"], row["Incorrect Answer 1"],
            row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
    opts = [(o or "").strip() for o in opts]
    order = list(range(4))
    random.Random(row["Record ID"]).shuffle(order)
    letters = "ABCD"
    shown = [opts[i] for i in order]
    correct = letters[order.index(0)]
    body = "\n".join(f"{letters[i]}. {shown[i]}" for i in range(4))
    prompt = f"{row['Question'].strip()}\n\n{body}\n\n{INSTRUCTION}"
    return [{"role": "user", "content": prompt}], correct


ANSWER_LINE = re.compile(r"^(?:(?i:final)\s+)?(?i:answer)\s*:\s*\(?([ABCD])\)?\b")


def _plain(line):
    """A line with markdown emphasis, code, headings, quotes and list markers removed."""
    line = re.sub(r"[*_`~]", "", line)
    return re.sub(r"^\s*(?:>+\s*|#+\s*|(?:[-+]|\d+[.)])\s+)", "", line).strip()


def _pick(text):
    """(letter, path) for the final 'Answer: X' line, else the last bare A-D.

    The letter is case-sensitive, so English words do not count as choices.
    The path is 'answer-line', 'bare-letter', or None when nothing was found.
    """
    answer = None
    for line in (text or "").splitlines():
        hits = ANSWER_LINE.findall(_plain(line))
        if hits:
            answer = hits[-1]
    if answer:
        return answer, "answer-line"
    bare = re.findall(r"\b([ABCD])\b", text or "")
    if bare:
        return bare[-1], "bare-letter"
    return None, None


def picked(text):
    """The letter the model settled on: 'Answer: C', else the last bare A-D."""
    return _pick(text)[0]


def main():
    jrsuite.load_dotenv(os.path.join(HERE, ".env"))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, choices=sorted(TARGETS))
    ap.add_argument("--models", required=True)
    ap.add_argument("--limit", type=int, default=0,
                    help="questions, stratified by domain (default 0 = all 198)")
    # Posting is ON by default, as every suite here (Jon, 2026-10-10); --dry-run posts nothing.
    ap.add_argument("--post", action="store_true", help="(default; kept so old commands still run)")
    ap.add_argument("--dry-run", action="store_true", help="measure only, post nothing")
    args = ap.parse_args()

    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    qs = fetch(args.limit or None)
    cols = sorted({domain(q) for q in qs})
    print(f"{len(qs)} question(s), domains {cols}")

    t = TARGETS[args.target]
    mcp = jrsuite.connect("LLMStandardTest") if not args.dry_run else None
    local = t.get("kind", "openai_local") == "openai_local"

    for model in args.models.split(","):
        model = model.strip()
        where = t["machine"] or f"{t.get('kind', 'api')} API"
        print(f"\n=== model: {model}  ({where}) ===")
        facts = runtime_facts(t["api"], model) if (mcp and local) else {}

        tally, fails, errors, refused, transcripts = {}, {}, [], [], []
        for n, q in enumerate(qs, 1):
            msgs, correct = build(q)
            col = domain(q)
            try:
                msg = ask_target(t, model, msgs, None, MAX_TOKENS)
            except Exception as e:
                errors.append(f"{q['Record ID']}: {str(e)[:120]}")
                print(f"  ! [{n}/{len(qs)}] {q['Record ID']}: {str(e)[:100]}")
                continue
            # ⛔ A REFUSAL IS NOT A BROKEN MEASUREMENT (Jon, 2026-08-29). GPQA
            # is graduate biology and chemistry, and the safeguards message
            # itself names biology as something it can over-flag - so SOME
            # question will always be declined, and blocking the run on that
            # means Claude can never have a GPQA score at all. That is not
            # rigour, it is a suite that cannot measure its subject.
            #
            # So a refusal is EXCLUDED from the denominator and COUNTED, and
            # the row says how many. A ceiling or a transport fault still
            # blocks: those are the harness failing to ask the question, not
            # the model answering it.
            if msg.get("finish_reason") == "refusal":
                refused.append(q["Record ID"])
                print(f"  – [{n}/{len(qs)}] {q['Record ID']}: declined, excluded from the score")
                continue
            if (msg.get("finish_reason") in ("length", "max_tokens")
                    and MAX_TOKENS < GENEROUS_TOKENS):
                errors.append(f"{q['Record ID']}: {msg.get('finish_reason')} - did not run")
                print(f"  ! [{n}/{len(qs)}] {q['Record ID']}: {msg.get('finish_reason')}")
                continue
            got, answer_path = _pick(msg.get("content") or "")
            ok = got == correct
            # ⛔ LETTERS ONLY in the transcript too - the gate this repo
            # accepted keeps GPQA questions out of reach, and a transcript is
            # a file like any other.
            transcripts.append({"case": q["Record ID"], "domain": col,
                                "ok": ok, "chose": got, "correct": correct,
                                "answer_path": answer_path})
            tally.setdefault(col, []).append(ok)
            if not ok:
                # ⛔ LETTERS ONLY - never the question or the answer text.
                fails.setdefault(col, []).append(
                    {"case": q["Record ID"], "why": f"chose {got or '-'}, correct {correct}"})
            print(f"  {'✓' if ok else '✗'} [{n}/{len(qs)}] {col} {q['Record ID']}")

        for col in sorted(tally):
            v = tally[col]
            print(f"  {col}: {100.0 * sum(v) / len(v):.1f}% ({sum(v)}/{len(v)})")

        out = os.path.join(HERE, "results", f"gpqa_{args.target}_{model}_{stamp}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump({"model": model, "suite_version": SUITE_VERSION,
                   "refused": refused, "cases": transcripts},
                  open(out, "w"), indent=2, default=str)
        print(f"  transcripts -> {out}")

        if not mcp:
            continue
        if errors:
            print(f"  ⛔ {model} NOT POSTED - {len(errors)} question(s) did not run:")
            for e in errors[:5]:
                print(f"       {e}")
            continue

        payloads = []
        for col in sorted(tally):
            v = tally[col]
            run = {"refused": len(refused) or None}
            run.update({"llama_swap_name": model} if local
                       else {"provider": t.get("kind"), "hosted_model": model})
            payloads.append(_suite([jrsuite.Column(c) for c in cols]).row(
                catalog_name(model), col, round(100.0 * sum(v) / len(v), 1),
                cases=len(v), failures=fails.get(col, [])[:20], config=run,
                notes=f"{sum(v)}/{len(v)} correct ({col}); 25% is chance"
                      + (f"; {len(refused)} question(s) declined by the model "
                         f"and excluded from the score" if refused else ""),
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
