# Evidence

Pure rules about quantitative evidence, with no I/O, so every layer can use them.

| File | Holds |
| --- | --- |
| `metrics.py` | the metric registry: what a reported metric is, its bounds, and the scale it is pooled on |
| `conversions.py` | effects and standard errors from what papers print: intervals, p values, counts, medians, 2x2 tables |
| `meta_analysis.py` | inverse-variance pooling (REML/DL/PM, HKSJ), heterogeneity, prediction intervals, subgroup tests, description |
| `distributions.py` | the Student t and chi-squared tails, so the package does not need scipy |
| `horizons.py` | reading a time horizon into one spelling, and folding a free-text label |

Each formula names its source in its docstring. `tests/domain/test_evidence_statistics.py`
checks them against published numbers: metafor on the BCG trials, Debray's and
the Cochrane Handbook's worked examples, and Wan's table.
