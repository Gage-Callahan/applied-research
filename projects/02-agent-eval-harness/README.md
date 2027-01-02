# Agent evaluation harness

Structured extraction from messy product listings: six fields, a frozen answer key, and a
record of why each answer failed.

## Result

Two OpenAI models, one run each on January 1, 2027, at low reasoning effort. **They tie:** 84.2%
and 85.0% of listings with every field right, and the interval on the difference spans zero. The
larger model cost 7.6 times as much.

120 items, `heldout` split. Evaluation set SHA-256 `776f5d9faae8e0ae6ed6154ccaf2edbe6140f58305f33f222c271fa957afa65e`.

Every accuracy and failure figure is computed by string comparison with the answer key. No model grades another model.

|  | gpt-6-luna | gpt-6.1-terra |
|---|---|---|
| Model version reported by API | gpt-6-luna | gpt-6.1-terra |
| All fields correct, strict | 84.2% [77.5%, 90.8%] | 85.0% [78.3%, 90.8%] |
| All fields correct, adjusted | 85.8% [79.2%, 91.7%] | 85.8% [79.2%, 91.7%] |
| Field accuracy, strict | 96.5% [94.9%, 98.1%] | 95.8% [93.9%, 97.6%] |
| Cost | $0.0061 | $0.0464 |
| Request time p50 / p95 | 1,064 / 1,509 ms | 1,532 / 2,689 ms |
| With retries and waits p50 / p95 | 1,087 / 4,213 ms | 1,561 / 14,429 ms |
| Tokens in / out | 11,552 / 9,846 | 11,552 / 6,978 |
| Refusals / truncations / retries | 0 / 0 / 11 | 0 / 0 / 11 |

Adjusted also accepts the same number written differently (227.5 for 227.50) and a full stop at the end. Everything below is strict.

**Accuracy by field**

| Field | gpt-6-luna | gpt-6.1-terra |
|---|---|---|
| `brand` | 92.5% [87.5%, 96.7%] | 98.3% [95.8%, 100.0%] |
| `product_type` | 94.2% [90.0%, 98.3%] | 86.7% [80.8%, 92.5%] |
| `color` | 100.0% (0 failures; true rate could be as low as 97.5%) | 99.2% [97.5%, 100.0%] |
| `size` | 100.0% (0 failures; true rate could be as low as 97.5%) | 100.0% (0 failures; true rate could be as low as 97.5%) |
| `material` | 93.3% [88.3%, 97.5%] | 90.8% [85.8%, 95.8%] |
| `price_usd` | 99.2% [97.5%, 100.0%] | 100.0% (0 failures; true rate could be as low as 97.5%) |

**Items with any error, by product**

| Product | gpt-6-luna | gpt-6.1-terra |
|---|---|---|
| wool sweater | 9 of 16 | 13 of 16 |
| fleece vest | 3 of 13 | 2 of 13 |
| hiking boot | 2 of 9 | 0 of 9 |
| running shoe | 2 of 12 | 1 of 12 |
| rain jacket | 1 of 11 | 0 of 11 |
| trail pack | 1 of 15 | 1 of 15 |
| water bottle | 1 of 16 | 0 of 16 |
| camp chair | 0 of 7 | 0 of 7 |
| duffel bag | 0 of 6 | 1 of 6 |
| sun hoodie | 0 of 15 | 0 of 15 |

**Failures, counted per field**

| Category | gpt-6-luna | gpt-6.1-terra |
|---|---|---|
| `unparseable_output` | 0 | 0 |
| `missing_field` | 8 | 2 |
| `hallucinated_value` | 2 | 2 |
| `format_mismatch` | 15 | 26 |
| `wrong_value` | 0 | 0 |
| `provider_error` | 0 | 0 |

**gpt-6.1-terra minus gpt-6-luna**, all fields correct, strict: +0.8 points, 95% CI [-5.8, +7.5] (paired bootstrap). The interval includes zero, so this set does not separate them. Only gpt-6-luna was right on 8 items; only gpt-6.1-terra on 9.

**gpt-6.1-terra minus gpt-6-luna**, all fields correct, adjusted: +0.0 points, 95% CI [-6.7, +6.7] (paired bootstrap). The interval includes zero, so this set does not separate them. Only gpt-6-luna was right on 8 items; only gpt-6.1-terra on 8.

Total cost: $0.0525, at OpenAI list price, checked 2027-01-01.

## What the real run showed

- **A small sample was misleading.** On the 30 development items the larger model led by 16.7
  points, 95% CI [+3.3, +30.0]. On the 120 held-out items the lead was 0.8. The development
  result is in `results/results_dev.md`.
- **Most errors come from ambiguous listings.** "Wool sweater", made from cordura, has the
  answer key `wool sweater` and `cordura`. Models often answer `sweater` and `wool, cordura`,
  which a person might too. That one product is 9 of 19 failed items for `gpt-6-luna` and 13 of
  18 for `gpt-6.1-terra`. The set is frozen, so the key stands. This breakdown was made after
  seeing the results.
- **The smaller model misses brands.** It returned null for a brand that was present 8 times,
  against once for the larger model.
- **`format_mismatch` is the wrong name for most of what it catches.** It is assigned when one
  string contains the other, so `sweater` for `wool sweater` counts as formatting. Only 2 of 15
  cases for `gpt-6-luna` and 1 of 26 for `gpt-6.1-terra` are format differences. The rule is
  unchanged, so read that row as "partly right".
- **The strict scorer rejects some correct answers**, such as `207.5` for `207.50`. The adjusted
  score accepts that and a trailing full stop, and nothing else. It was committed (`aeb8f22`)
  after the development run and before the held-out run.

**Limits.** One run per model, so run-to-run variation is not measured. The listings are
synthetic. The API reports the model alias and no dated version, so a later run may reach a
different model. Cost is reported tokens times list price, not an invoice; all 300 calls,
development included, come to $0.07.

## Reproduce

```bash
uv run python -m agent_eval.evaluate --report-only   # rebuild the tables from stored calls, free
uv run python -m agent_eval.evaluate                 # new run; needs OPENAI_API_KEY, costs money
```

A new run stops a model once it has cost $2. The Claude models in `evaluate.py` need
`--extra real` and `ANTHROPIC_API_KEY`.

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

## Faults in the harness that real models exposed

The mocks passed with all of these present. The last one was in the new provider code and
appeared on the first real request.

- **The answer key was in every prompt.** Mocks need it. A real model would have been handed
  the answers. It now goes only to providers that declare they read it, and a test checks that.
- **Setup errors were scored as model failures.** A wrong key would have been published as a
  model at 0%. These now stop the run.
- **Correct prices could be marked wrong.** Parsing the JSON number `40.50` produced `40.5`,
  which does not match `40.50`. Decimals are now kept as written.
- **The digest was recorded but never checked.** A changed file would have run normally. The
  full hash is now committed and verified before any call.
- **An empty account looked like a rate limit.** OpenAI sends both as HTTP 429. It would have
  been retried and then scored as the model failing. It now stops the run.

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
unless `OPENAI_API_KEY` is set. CI has no key. It does rescore every committed real answer and
check that the published tables match.

`AnthropicProvider` is tested through the real SDK against a fake network. It has not been used
with the live service.
