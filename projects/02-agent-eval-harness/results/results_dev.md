30 items, `dev` split. Evaluation set SHA-256 `776f5d9faae8e0ae6ed6154ccaf2edbe6140f58305f33f222c271fa957afa65e`.

Every accuracy and failure figure is computed by string comparison with the answer key. No model grades another model.

|  | gpt-6-luna | gpt-6.1-terra |
|---|---|---|
| Model version reported by API | gpt-6-luna | gpt-6.1-terra |
| All fields correct, strict | 73.3% [56.7%, 86.7%] | 90.0% [76.7%, 100.0%] |
| All fields correct, adjusted | 80.0% [63.3%, 93.3%] | 90.0% [76.7%, 100.0%] |
| Field accuracy, strict | 95.0% [91.7%, 97.8%] | 96.7% [92.2%, 100.0%] |
| Cost | $0.0016 | $0.0126 |
| Request time p50 / p95 | not separated | not separated |
| With retries and waits p50 / p95 | 1,185 / 3,194 ms | 1,655 / 19,973 ms |
| Tokens in / out | 2,946 / 2,534 | 2,946 / 1,935 |
| Refusals / truncations / retries | 0 / 0 / 2 | 0 / 0 / 12 |

Adjusted also accepts the same number written differently (227.5 for 227.50) and a full stop at the end. Everything below is strict.

**Accuracy by field**

| Field | gpt-6-luna | gpt-6.1-terra |
|---|---|---|
| `brand` | 86.7% [73.3%, 96.7%] | 96.7% [90.0%, 100.0%] |
| `product_type` | 90.0% [76.7%, 100.0%] | 90.0% [76.7%, 100.0%] |
| `color` | 100.0% (0 failures; true rate could be as low as 90.0%) | 96.7% [90.0%, 100.0%] |
| `size` | 100.0% (0 failures; true rate could be as low as 90.0%) | 100.0% (0 failures; true rate could be as low as 90.0%) |
| `material` | 96.7% [90.0%, 100.0%] | 96.7% [90.0%, 100.0%] |
| `price_usd` | 96.7% [90.0%, 100.0%] | 100.0% (0 failures; true rate could be as low as 90.0%) |

**Items with any error, by product**

| Product | gpt-6-luna | gpt-6.1-terra |
|---|---|---|
| wool sweater | 2 of 2 | 2 of 2 |
| duffel bag | 1 of 2 | 0 of 2 |
| sun hoodie | 2 of 4 | 1 of 4 |
| fleece vest | 1 of 4 | 0 of 4 |
| hiking boot | 1 of 4 | 0 of 4 |
| running shoe | 1 of 4 | 0 of 4 |
| camp chair | 0 of 3 | 0 of 3 |
| rain jacket | 0 of 2 | 0 of 2 |
| trail pack | 0 of 2 | 0 of 2 |
| water bottle | 0 of 3 | 0 of 3 |

**Failures, counted per field**

| Category | gpt-6-luna | gpt-6.1-terra |
|---|---|---|
| `unparseable_output` | 0 | 0 |
| `missing_field` | 3 | 1 |
| `hallucinated_value` | 0 | 0 |
| `format_mismatch` | 6 | 5 |
| `wrong_value` | 0 | 0 |
| `provider_error` | 0 | 0 |

**gpt-6.1-terra minus gpt-6-luna**, all fields correct, strict: +16.7 points, 95% CI [+3.3, +30.0] (paired bootstrap). The interval excludes zero. Only gpt-6-luna was right on 0 items; only gpt-6.1-terra on 5.

**gpt-6.1-terra minus gpt-6-luna**, all fields correct, adjusted: +10.0 points, 95% CI [-3.3, +23.3] (paired bootstrap). The interval includes zero, so this set does not separate them. Only gpt-6-luna was right on 1 items; only gpt-6.1-terra on 4.

Total cost: $0.0142, at OpenAI list price, checked 2027-01-01.
