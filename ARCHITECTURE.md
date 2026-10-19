# JunctionRelay_LLMStandardTest

Jon's implementations of published benchmarks: what a model **knows**, beside
[LLMAgentTest](../JunctionRelay_LLMAgentTest/ARCHITECTURE.md) (does it do the job). Each is its own JR tab.

| Script | JR tab | Asks |
|---|---|---|
| `gpqa.py` | JR GPQA Diamond | 198 graduate science questions, four choices (25% is chance) |
| `math500.py` | JR MATH-500 | competition maths over five levels, scored on the final answer |
| `ruler.py` | JR RULER | recall at several context lengths: where the usable window ends |

```
    python3 gpqa.py    --target spark-c --models qwen3.8-flash-next [--limit 60]
    python3 math500.py --target spark-c --models qwen3.8-flash-next [--limit 100]
    python3 ruler.py   --target spark-c --models qwen3.8-flash-next [--lengths 4000,16000,64000]
    ... --dry-run                                     # measure only, post nothing
```

Posts by default, one model at a time, all or nothing ([JunctionRelay_LLMSuiteKit](../JunctionRelay_LLMSuiteKit/README.md)).
Targets and cloud keys as in the kit. Run from the coordinating machine, with the sibling checkouts
`JunctionRelay_LLMSuiteKit` and `JunctionRelay_LLMSpeedTest` beside this one.

- ⛔ **Contamination is real.** The datasets are fetched into `data/` (gitignored) and never
  committed; GPQA is gated for that reason.
- Moved from LLMAgentTest (then LLMReasoningTest) on 2026-10-11; history before that is there.
