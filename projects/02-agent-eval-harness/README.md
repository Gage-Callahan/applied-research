# Agent evaluation harness

Structured extraction from messy product listings: six fields, a frozen answer key, and a
record of why each answer failed.

## Real-model results

**None yet.** The harness is ready to run against Claude models and no run has been made, so
this project makes no claim about any model. Results will be written to `results/results.md`.

```bash
# needs ANTHROPIC_API_KEY in the environment; this spends money
uv run --extra real python -m agent_eval.evaluate
```

By default this sends the 120 held-out items to `claude-haiku-5-5` and `claude-sonnet-5-6`,
and stops a model once it has cost $2. It writes `results/runs.sqlite`, `results.json` and
`results.md`. `--split dev` runs the 30 development items. `--report-only` rebuilds the report
from stored calls for free.

## What is deterministic and what is not

| Deterministic | Not deterministic |
|---|---|
| Scoring: every accuracy and failure figure is a string comparison with the answer key | The models' answers, which can differ between runs |
| Bootstrap intervals, which are seeded | Latency and retries |
| Cost: reported tokens times list price | |

**No model grades another model.** There is no LLM judge, so there is no judge agreement to
report. Scores are recomputed from stored output, so they can be checked without an API key.

## What is recorded

Each run stores the evaluation set's SHA-256, the prompt's hash, the settings and the prices
used. Each call stores the model version the API reported, tokens in and out, cost, wall-clock
latency, retries, refusal, truncation, and the raw output. The report refuses a run made on a
different evaluation set, or one that does not cover the split exactly once.

Evaluation set: `data/tasks.jsonl`, SHA-256
`776f5d9faae8e0ae6ed6154ccaf2edbe6140f58305f33f222c271fa957afa65e`.

## Faults found while preparing for real models

The mocks could not expose any of these, because they passed with all four present.

- **The answer key was in every prompt.** Mocks need it. A real model would have been handed
  the answers. It now goes only to providers that declare they read it, and a test checks that.
- **Setup errors were scored as model failures.** A wrong key would have been published as a
  model at 0%. These now stop the run.
- **Correct prices could be marked wrong.** Parsing the JSON number `40.50` produced `40.5`,
  which does not match `40.50`. Decimals are now kept as written.
- **The digest was recorded but never checked.** A changed file would have run normally. The
  full hash is now committed and verified before any call.

## Mock output

This is what CI runs. **It is not a model comparison:** the mocks read the answer key and make
mistakes at configured rates.

```
heldout split · 120 items · set digest 776f5d9faae8e0ae

provider           exact          95% CI   field   p50 ms   p95 ms
------------------------------------------------------------------
mock-small         0.117    [0.06, 0.17]   0.607      178      259
mock-baseline      0.225    [0.15, 0.30]   0.731      334      502
mock-large         0.300    [0.22, 0.38]   0.814     1290     1925

primary failure mode, share of items
  mock-small      missing_field 44%, format_mismatch 28%, unparseable_output 14%, none 12%
  mock-baseline   missing_field 47%, format_mismatch 24%, none 22%, unparseable_output 6%
  mock-large      missing_field 49%, none 30%, format_mismatch 18%, unparseable_output 2%
```

---

## Four commitments

**The eval set is frozen and hashed.** Every run records a SHA-256 digest of the task
file, and stops if it is not the committed one. Eval sets drift — items get fixed, ambiguous
ones get deleted — and each edit silently moves the baseline.

**Dev and held-out splits are separated and the separation is *tested*.**
`assert_splits_disjoint` fails the run if an item id appears in both. Prompts are tuned
against `dev` only. Iterating prompts against the evaluation set is the same leak as
[project 01](../01-leakage-audit/), arriving through a different door: the number rises,
the capability doesn't. A harness that merely asserts it is clean is not the same as one
that checks.

**Confidence intervals on everything.** `mock-baseline` at 0.225 and `mock-large` at
0.300 have overlapping intervals on 120 items, [0.15, 0.30] and [0.22, 0.38], even though the
second mock is configured to be more accurate. A gap that size on a set this small does not
settle which is better.

**Failures are categorised, not counted.** An aggregate of 0.73 could be a model slightly
wrong everywhere, or one that is perfect on 90% of items and emits unparseable output on
the rest. Those have different fixes, and the second is invisible in a single number.
The taxonomy is in [`agent_eval/scoring.py`](agent_eval/scoring.py):

| Failure | Meaning | Usually fixed by |
|---|---|---|
| `unparseable_output` | No JSON object recoverable | Constrained decoding, or a stricter output contract |
| `missing_field` | Field present in the listing, absent from output | Prompt, or a required-field retry |
| `hallucinated_value` | Value invented, or supplied for a field that isn't in the listing | The hard one. Usually needs a verification pass |
| `format_mismatch` | Right content, wrong shape | Normalisation, not model choice |
| `wrong_value` | Close but incorrect | Retrieval or context, rarely prompting |
| `provider_error` | Timeout, rate limit, refusal | Infrastructure |

---

## No LLM judge, deliberately

A judge model introduces a second system whose errors correlate with the system under
test, and whose agreement with human raters is itself unvalidated. For a task with
verifiable ground truth, normalised string comparison is strictly better: reproducible,
free, and auditable line by line.

The normalisation rules all live in one function, `normalise()`, because every one of
them is a judgement call that moves the score. They belong somewhere a reviewer can read
and argue with them, not scattered through the comparison code.

---

## A scoring bug, now a test

The first version scored an omitted key as `missing_field` even when the ground truth was
`null`, which penalised correct behaviour on the fifth of listings that genuinely lack a
field. The fix is in `score_item`, and `test_omitting_a_genuinely_absent_field_is_correct`
holds it in place.

`missing_field` is still the largest failure category above. That is the mock's own setting:
it drops each of six fields 8% of the time, so about 39% of items lose at least one.

---

## Running it

```bash
uv run python -m agent_eval.harness                          # mocks, no key
uv run --extra real pytest tests/test_scoring.py tests/test_real_eval.py
```

One test is marked `live`. It makes a single paid call on a development item and is skipped
unless `ANTHROPIC_API_KEY` is set. CI has no key.

`OpenAICompatibleProvider` covers other endpoints with the same interface. It is tested against
canned responses only and has not been used with a real service.
