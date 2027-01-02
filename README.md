# Applied Research

One model, one dataset with no edge in it, three ways to validate.

| Protocol | Reported annualised Sharpe | 95% CI | True value |
|---|---|---|---|
| Shuffled k-fold | 4.03 | [3.21, 4.87] | 0 |
| Purged k-fold + embargo | 0.11 | [-0.75, 0.91] | 0 |
| Purged k-fold + embargo, one lookahead feature | 1.38 | [0.63, 2.12] | 0 |

The series is a GARCH(1,1) process with zero conditional mean, so the true out-of-sample edge is exactly zero and any reported edge is a direct measurement of contamination. The third row uses the same verified-clean splitter as the second: purging protects the split and cannot see a feature built with hindsight.

```bash
uv run python -m leakage_audit.experiment
```

Run from a clone with [uv](https://docs.astral.sh/uv/) installed. It takes seconds, downloads no data, and also prints an unpurged walk-forward row and the "wrong" figures below.

## Three ways I got this wrong

- **Annualising overlapping returns.** Hourly observations of a 24-hour return share 23 hours. Annualising as if they were independent inflates Sharpe by √24, and turns the shuffled 4.03 into 19.75.
- **iid bootstrap on serially dependent P&L.** It gives the purged row an interval 0.52 wide instead of 1.66. Over 200 independent zero-edge series it excluded zero 61% of the time; a 95% interval should do so 5% of the time.
- **A leakage injector that did not leak.** The forward return was mixed into unit-variance noise without being standardised first. Its correlation with the target was 0.01 instead of 0.16, the Sharpe was 0.12 instead of 1.38, and lookahead appeared harmless.

Purging and embargo are implemented from the text of López de Prado, *Advances in Financial Machine Learning* (2018), ch. 7. No code from the book is used.

## How it is checked

`uv run pytest` reruns the table and compares it with the committed results and with this page. It also asserts that:

- train and test share no rows, and the purge gap is at least the label horizon on both sides of every fold
- causal features are byte-identical after every future bar is corrupted
- the leak detectors catch leaks planted on purpose, name the right column, and count the right number of rows

## Limits

- The table is one series. Over 200 series, purged k-fold averages a Sharpe of -0.02 with a standard error of 0.04, which is consistent with zero.
- The block-bootstrap intervals above are still too narrow: they cover zero in 88% of those series, not 95%. A bootstrap of one P&L path cannot see the dependence that shared training data creates between folds, which is a likely cause but not one I have isolated.
- This measures how much these protocols overstate an edge on this process. It says nothing about the size of leakage on real data.

`uv run python -m leakage_audit.calibration` reproduces the 200-series figures in about two minutes. Method and design notes are in [projects/01-leakage-audit](projects/01-leakage-audit/).

## Also here

- [Agent evaluation harness](projects/02-agent-eval-harness/): a frozen, hashed evaluation set, and failures sorted by cause. Two OpenAI models tie on 120 held-out items, 84.2% and 85.0%, after the larger one led by 16.7 points on 30 development items.
- [Transformer from primitives](projects/03-pytorch-from-scratch/): attention and a KV cache written from matrix operations and tested for equivalence, with CPU benchmarks.

M.S. Applied and Computational Mathematics, Johns Hopkins (in progress). Six years building and running systematic trading systems in Python and C#.
