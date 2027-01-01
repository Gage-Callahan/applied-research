# Leakage audit

Measures how much edge a validation protocol reports when there is none to find.

![Sharpe by protocol](figures/sharpe_by_protocol.png)

| Protocol | AUC | Sharpe | 95% CI | Contaminated train rows | Non-causal features |
|---|---|---|---|---|---|
| Shuffled k-fold | 0.65 | 4.03 | [3.21, 4.87] | 100.0% | none |
| Walk-forward, no purge | 0.51 | 0.24 | [-0.65, 1.10] | 2.2% | none |
| Purged k-fold + embargo | 0.50 | 0.11 | [-0.75, 0.91] | 0.0% | none |
| Purged k-fold + embargo, one lookahead feature | 0.54 | 1.38 | [0.63, 2.12] | 0.0% | `sentiment_score` |

19,905 hourly observations, 24-hour labels, 5 folds, 1% embargo, seed 7. The last two columns are the output of the two leak detectors. Each is blind to what the other finds.

## Setup

- **Data.** GARCH(1,1) log returns: past-determined volatility times an iid normal shock. The conditional mean is zero by construction.
- **Label.** The sign of the next 24-hour log return.
- **Features.** Momentum, volatility, z-score and absolute return over 6, 24 and 72 hours, plus hour and weekday. All causal.
- **Model.** Gradient-boosted trees with fixed settings and seed. No tuning.
- **P&L.** Long or short one unit by predicted class, times the 24-hour **log** return. Log returns matter: a zero-mean log return has a positive mean in simple terms, which would give a long position a small real edge.
- **Lookahead feature.** Noise mixed with the standardised forward return at a target correlation of 0.15.

## The splitter

`PurgedKFold` takes contiguous test folds and drops a training row if its label window touches the fold's, or if it starts within the embargo that follows. Both rules are written from the text of López de Prado (2018), ch. 7. It takes a start and end time per row and knows nothing about prices.

`leakage_report` counts training rows whose label window touches any test window. `noncausal_columns` rebuilds the features after corrupting everything past a cutoff and lists the columns that changed earlier than it, compared byte for byte.

## The interval

The 95% interval is a circular block bootstrap with blocks of seven label horizons (one week). Coverage was measured on 200 independent zero-edge series under purged k-fold:

| Block length | Interval covers zero |
|---|---|
| 1 (iid) | 39.0% |
| 24 (one horizon) | 82.5% |
| 168 (seven horizons) | 88.0% |

None reaches 95%. Treat the intervals as somewhat too narrow.

## What does not leak here

An earlier version labelled the first row "shuffled k-fold + global scaling" and credited part of the effect to fitting the scaler on all rows. It contributed nothing: tree splits depend only on the order of values, and predictions were identical with and without it. The scaling step has been removed. It can matter for models that are sensitive to scale; this experiment does not test that.

## Run

```bash
uv run python -m leakage_audit.experiment    # both tables, a few seconds
uv run python -m leakage_audit.calibration   # coverage over 200 series, about two minutes
uv run python -m leakage_audit.figures
```

## References

- López de Prado, M. (2018). *Advances in Financial Machine Learning*, ch. 7.
- Kaufman, S., Rosset, S., Perlich, C., Stitelman, O. (2012). Leakage in Data Mining: Formulation, Detection, and Avoidance. *ACM TKDD*.
