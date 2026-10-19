#!/usr/bin/env python3
"""RULER-style long context - how far a model actually holds, by length.

    python3 ruler.py --target cheyenne --models <id> [--lengths 4000,16000,64000] [--dry-run]
    python3 ruler.py --target claude   --models claude-opus-5

⛔ THE COLUMN IS THE CONTEXT LENGTH. That is the whole point: a model does not
"pass long context", it holds up to some length and then stops, and the length
where it stops is the number worth knowing. One pass/fail needle - which is
what this repo had - answers a question nobody asked, and every model passed it.

⚠️ THIS IS THE FLEET'S MOST DIRECTLY USEFUL BENCH. The serving map offers the
same weights at 128K and 256K, and the speed matrix already prices that choice
in tok/s and VRAM. It could not say whether the longer window WORKS. This can.

Tasks are the synthetic RULER family (Hsieh et al.), generated here rather than
downloaded - they are constructions, not a dataset, so there is nothing to
fetch and nothing to go stale:
  niah_multikey    one needle among many decoy keys
  niah_multivalue  one key, several values, all of them wanted
  vt               variable tracking - follow a chain of assignments
  fwe              frequent word extraction - aggregate over the whole context

⛔ Every task is checked by exact string containment. No model grades another.
"""
import argparse, json, os, random, re, string, sys

# The shared kit (the sibling JunctionRelay_LLMSuiteKit checkout, or JR_SUITEKIT names it).
sys.path.insert(0, os.environ.get("JR_SUITEKIT")
                or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "JunctionRelay_LLMSuiteKit"))
import jrsuite                                                       # noqa: E402  posting to JR
from labtargets import (TARGETS, MAX_TOKENS, GENEROUS_TOKENS,        # noqa: E402  this lab's boxes
                        ask_target, runtime_facts, catalog_name)

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = "LLMAgentTest ruler.py"
SUITE = "RULER"

# ⛔ Bump when a change could move a score - see the suite_version rule in JunctionRelay_LLMSuiteKit/jrsuite.py.
#   1  INVALID, never posted for Claude: the needles read as a dump of keys
#      and record values, and safeguards refused all 32 cases.
#   2  INVALID: rewriting the needles was not enough - the FILLER was random
#      word salad, which reads as obfuscated content and was refused too.
#   3  INVALID: needle values could carry a leading zero, which the question
#      then asked to be reported as "the number" - correct answers scored
#      wrong.
#   4  values start 1-9; transcripts kept so a failure can be checked.
#   5  metric ruler_ctx_<N>k (family ruler); v4 posted ctx_<N>k, whose family "ctx" split each column in two.
SUITE_VERSION = "5"
SUITE_NAME = 'JR RULER'             # JR shows the suite by its own words (BENCHMARK-CONTRACT.md)
FAMILY = "ruler"
SUITE_DESCRIPTION = "Long-context recall: needles hidden at several context lengths. Shows where a model's usable window really ends."

def _suite(columns):
    """This suite as it describes itself to JR, with the columns this run covers."""
    return jrsuite.Suite(key=SUITE, name=SUITE_NAME, version=SUITE_VERSION, family=FAMILY,
                         description=SUITE_DESCRIPTION, source=SOURCE, columns=columns)

CHARS_PER_TOKEN = 2.3            # measured on THESE log lines, not on prose
DEFAULT_LENGTHS = [4000, 16000, 32000, 64000]

WORDS = ("river stone lantern harbour meadow copper ember thistle marble "
         "willow cobalt drifting quarry beacon hollow amber cinder trellis "
         "verdant pillar cascade shale timber lattice").split()


def filler(rnd, approx_tokens):
    """⛔ REALISTIC LOG LINES, NOT WORD SALAD. The first version joined random
    words into grammar-free sentences, and Claude's safeguards refused every
    case - not because of the needles, which were rewritten once already, but
    because pages of word salad read as obfuscated or encoded content.

    This is the SAME filler the reasoning suite's 32K needle uses, which is
    proven to pass: ordinary rack telemetry, dull and grammatical. Filler has
    to be boring, and boring means plausible - not random."""
    want = int(approx_tokens * CHARS_PER_TOKEN)
    out, n = [], 0
    while n < want:
        s = (f"Log entry {len(out):05d}: rack {rnd.randint(1, 9)} fan "
             f"{rnd.randint(1, 4)} at {rnd.randint(100, 999)} rpm, intake "
             f"{rnd.randint(18, 32)}C, status "
             f"{rnd.choice(['nominal', 'elevated', 'cooling'])}, checked by "
             f"{rnd.choice(['jon', 'sam', 'ada', 'lee'])} on shift {rnd.randint(1, 3)}.")
        out.append(s)
        n += len(s) + 1
    return out


def _key(rnd):
    """⛔ A RACK, NOT A "KEY". The first version planted "The record for key
    ABCD-1234 is 4355579" - a dump of keys and record values - and Claude's
    safeguards refused EVERY case, all 32. That is the SECOND time this repo
    wrote synthetic data reading like leaked credentials; the 32K needle did it
    with a "maintenance passphrase". Needles must be boring on their face."""
    return "R" + "".join(rnd.choice(string.digits) for _ in range(2)) + "-" + \
           "".join(rnd.choice(string.ascii_uppercase) for _ in range(2))


def _val(rnd):
    """⛔ NO LEADING ZERO. "0499921" is a string, not a number, and the question
    asks for "the number only" - so a model that traces the chain perfectly
    answers "499921" and a substring check calls it wrong. Opus lost a case to
    exactly that, and it was the generator's fault, not the model's."""
    return rnd.choice("123456789") + "".join(rnd.choice(string.digits) for _ in range(6))


def task_niah_multikey(rnd, tokens):
    lines = filler(rnd, tokens)
    keys = [_key(rnd) for _ in range(8)]
    vals = [_val(rnd) for _ in keys]
    spots = sorted(rnd.sample(range(len(lines)), len(keys)))
    for spot, k, v in zip(spots, keys, vals):
        lines[spot] = f"Rack {k} was serviced at hour {v}."
    i = rnd.randrange(len(keys))
    q = (f"At what hour was rack {keys[i]} serviced? "
         f"Answer with the number only.")
    return lines, q, [vals[i]]


def task_niah_multivalue(rnd, tokens):
    lines = filler(rnd, tokens)
    k = _key(rnd)
    vals = [_val(rnd) for _ in range(4)]
    for spot, v in zip(sorted(rnd.sample(range(len(lines)), len(vals))), vals):
        lines[spot] = f"Rack {k} was serviced at hour {v}."
    q = (f"List every hour at which rack {k} was serviced. "
         f"Answer with the numbers only, separated by commas.")
    return lines, q, vals                          # ⛔ ALL of them, not the last


def task_vt(rnd, tokens):
    """A chain of assignments: X1 = 481920, X2 = X1, X3 = X2 ... Recall is not
    enough - the model has to follow the chain across the whole context."""
    lines = filler(rnd, tokens)
    start = _val(rnd)
    names = [f"VAR_{''.join(rnd.choice(string.ascii_uppercase) for _ in range(3))}"
             for _ in range(5)]
    steps = [f"{names[0]} = {start}."] + \
            [f"{names[i + 1]} = {names[i]}." for i in range(len(names) - 1)]
    for spot, st in zip(sorted(rnd.sample(range(len(lines)), len(steps))), steps):
        lines[spot] = st
    q = f"What is the numeric value of {names[-1]}? Answer with the number only."
    return lines, q, [start]


def task_fwe(rnd, tokens):
    """Aggregation over the WHOLE context - a model that only reads the ends
    cannot answer it, however good its recall."""
    lines = filler(rnd, tokens)
    word = "zephyrine"
    n = rnd.randint(12, 20)
    for spot in rnd.sample(range(len(lines)), n):
        lines[spot] = lines[spot][:-1] + f" {word}."
    q = (f"How many times does the word '{word}' appear in the text above? "
         f"Answer with the number only.")
    return lines, q, [str(n)]


TASKS = {"niah_multikey": task_niah_multikey, "niah_multivalue": task_niah_multivalue,
         "vt": task_vt, "fwe": task_fwe}


def build(task, tokens, seed):
    rnd = random.Random(seed)
    lines, q, expect = TASKS[task](rnd, tokens)
    body = "\n".join(lines)
    return ([{"role": "user", "content": f"{body}\n\n{q}"}], expect)


def main():
    jrsuite.load_dotenv(os.path.join(HERE, ".env"))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, choices=sorted(TARGETS))
    ap.add_argument("--models", required=True)
    ap.add_argument("--lengths", default=",".join(str(x) for x in DEFAULT_LENGTHS),
                    help="context lengths in tokens, comma-separated")
    ap.add_argument("--samples", type=int, default=2, help="samples per task per length")
    # Posting is ON by default, as every suite here (Jon, 2026-10-10); --dry-run posts nothing.
    ap.add_argument("--post", action="store_true", help="(default; kept so old commands still run)")
    ap.add_argument("--dry-run", action="store_true", help="measure only, post nothing")
    args = ap.parse_args()

    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lengths = [int(x) for x in args.lengths.split(",")]
    t = TARGETS[args.target]
    mcp = jrsuite.connect("LLMStandardTest") if not args.dry_run else None
    local = t.get("kind", "openai_local") == "openai_local"
    cols = [f"ctx_{l // 1000}k" for l in lengths]

    for model in args.models.split(","):
        model = model.strip()
        where = t["machine"] or f"{t.get('kind', 'api')} API"
        print(f"\n=== model: {model}  ({where}) ===")
        facts = runtime_facts(t["api"], model) if (mcp and local) else {}

        tally, fails, errors, transcripts = {}, {}, [], []
        for length in lengths:
            col = f"ctx_{length // 1000}k"
            for task in TASKS:
                for s in range(args.samples):
                    msgs, expect = build(task, length, seed=20260828 + s)
                    try:
                        msg = ask_target(t, model, msgs, None, MAX_TOKENS)
                    except Exception as e:
                        # ⛔ SAY SO IMMEDIATELY. Collecting errors silently made
                        # a run where every case failed look like a hang - 15
                        # minutes of a bare header while the cause was known on
                        # the first call (Jon, 2026-08-29).
                        errors.append(f"{col}/{task}#{s}: {str(e)[:120]}")
                        print(f"  ! {col}/{task}#{s}: {str(e)[:110]}")
                        continue
                    fr = msg.get("finish_reason")
                    if fr == "refusal" or (fr in ("length", "max_tokens")
                                           and MAX_TOKENS < GENEROUS_TOKENS):
                        errors.append(f"{col}/{task}#{s}: {fr} - did not run")
                        print(f"  ! {col}/{task}#{s}: {fr} - did not run")
                        continue
                    text = msg.get("content") or ""
                    ok = all(e in text for e in expect)
                    transcripts.append({"case": f"{col}/{task}#{s}", "ok": ok,
                                        "expected": expect, "answer": text[-1500:]})
                    tally.setdefault(col, []).append(ok)
                    if not ok:
                        fails.setdefault(col, []).append(
                            {"case": f"{task}#{s}", "why": f"missing {[e for e in expect if e not in text]}"})
                    print(f"  {'✓' if ok else '✗'} {col}/{task}#{s}")
            v = tally.get(col, [])
            if v:
                print(f"  {col}: {100.0 * sum(v) / len(v):.1f}% ({sum(v)}/{len(v)})")

        out = os.path.join(HERE, "results", f"ruler_{args.target}_{model}_{stamp}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump({"model": model, "suite_version": SUITE_VERSION, "cases": transcripts},
                  open(out, "w"), indent=2, default=str)
        print(f"  transcripts -> {out}")

        if not mcp:
            continue
        if errors:
            print(f"  ⛔ {model} NOT POSTED - {len(errors)} case(s) did not run:")
            for e in errors[:5]:
                print(f"       {e}")
            continue

        payloads = []
        for col in cols:
            v = tally.get(col)
            if not v:
                continue
            run = {"llama_swap_name": model} if local else {"provider": t.get("kind"), "hosted_model": model}
            # ⛔ The metric is ruler_ctx_4k (family "ruler", column "ctx_4k"). Until v5 it was
            # ctx_4k, whose family "ctx" left column "4k" beside a declared, untested "ctx_4k".
            payloads.append(_suite([jrsuite.Column(c, c.split("_", 1)[1].upper()) for c in cols]).row(
                catalog_name(model), col, round(100.0 * sum(v) / len(v), 1),
                cases=len(v), failures=fails.get(col, [])[:20], config=run,
                notes=f"{sum(v)}/{len(v)} at {col}",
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
