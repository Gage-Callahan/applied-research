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
