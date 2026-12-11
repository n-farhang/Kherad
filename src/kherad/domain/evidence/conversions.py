"""Standard errors and effect sizes from what papers actually print.

Almost no paper reports an estimate with its standard error on the scale it
should be pooled on. Papers print a 95% interval, a p value, counts in two
arms, a median with its quartiles, or a proportion and a sample size. Each of
these determines, or approximately determines, what a meta-analysis needs;
every function here is one such derivation, and every one says what it
assumed, so the assumption travels with the number into the synthesis and a
reader can disagree with it.

Sources: Cochrane Handbook v6.5, ch. 6 (§6.3.1 SE from a CI and from a
p value; §6.4 dichotomous; §6.5.2 continuous and the t-based CI for small
samples); Borenstein et al., *Introduction to Meta-Analysis* (2009), ch. 4
(Hedges' g and its variance); Wan et al., BMC Med Res Methodol 2014
(SD from the range and the IQR); Luo et al., Stat Methods Med Res 2018
(the mean from medians); Debray et al., Stat Methods Med Res 2019 (SE of a
c-statistic from event counts);
Chinn, Stat Med 2000 (SMD and log odds ratio).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from kherad.domain.evidence.distributions import normal_quantile, t_quantile
from kherad.domain.evidence.metrics import LOGIT, Metric, to_pooling_scale

#: Below this sample size an interval around a mean is t-based, not normal.
SMALL_SAMPLE = 60


@dataclass
class Derived:
    """A number derived from what was reported, with how and on what assumption."""

    value: float
    se: float | None = None
    how: str = ""
    assumptions: list[str] = field(default_factory=list)


def z_for(level: float) -> float:
    return normal_quantile(0.5 + level / 200.0)


def se_from_interval(metric: Metric, low: float, high: float, *, level: float = 95.0,
                     n: float | None = None) -> Derived | None:
    """SE on the pooling scale from an interval printed on the natural scale.

    The bounds are transformed first and the width is divided on the pooling
    scale, which is the only scale on which the interval is symmetric: a ratio's
    interval in the log, a proportion's or an AUC's in the logit (Cochrane
    §6.3.1; Debray et al. 2017). A mean difference from a small sample was
    built with t, not z (§6.5.2.3).
    """
    if not 0.0 < level < 100.0 or not high > low:
        return None
    lo, hi = to_pooling_scale(metric, low), to_pooling_scale(metric, high)
    if lo is None or hi is None:
        return None
    assumptions = [f"the {level:g}% interval is symmetric on the {metric.scale} scale"]
    divisor = z_for(level)
    if metric.scale == "identity" and metric.family in {"difference", "other"} and n and 2 < n < SMALL_SAMPLE:
        divisor = t_quantile(0.5 + level / 200.0, n - 2)
        assumptions.append(f"a small-sample interval, built with t on {n - 2:g} degrees of freedom")
    se = (hi - lo) / (2.0 * divisor)
    return Derived(se, se, f"from the {level:g}% interval on the {metric.scale} scale", assumptions) if se > 0 else None


def se_from_p(pooled_estimate: float, p: float) -> Derived | None:
    """SE from an exact two-sided p value (Cochrane §6.3.2). Never from "p < 0.05"."""
    if not 0.0 < p < 1.0 or pooled_estimate == 0:
        return None
    z = normal_quantile(1.0 - p / 2.0)
    return Derived(abs(pooled_estimate) / z, abs(pooled_estimate) / z, "from the exact two-sided p value",
                   ["the test was a Wald test on the pooling scale"]) if z > 0 else None


def logit_proportion(p: float, n: float) -> Derived | None:
    """A proportion of ``n`` on the logit scale, with its binomial SE.

    ``x = p * n`` successes; var(logit) = 1/x + 1/(n - x). A proportion of 0
    or 1 has no logit, so half a count is added to each cell, which is the
    standard correction and is recorded as one.
    """
    if not n or n < 1 or not 0.0 <= p <= 1.0:
        return None
    x = p * n
    assumptions: list[str] = []
    if x < 0.5 or n - x < 0.5:
        x_c, n_c = x + 0.5, n + 1.0
        assumptions.append("0.5 added to each count because the proportion was 0 or 1")
        return Derived(math.log(x_c / (n_c - x_c)), math.sqrt(1.0 / x_c + 1.0 / (n_c - x_c)),
                       "binomial variance on the logit scale", assumptions)
    return Derived(math.log(x / (n - x)), math.sqrt(1.0 / x + 1.0 / (n - x)),
                   "binomial variance on the logit scale", assumptions)


def auc_from_counts(auc: float, n_events: float, n_non_events: float) -> Derived | None:
    """AUC (c-statistic) on the logit scale, SE from the event counts.

    Newcombe's variance as Debray et al. (Stat Methods Med Res 2019, eq. 3-4)
    use it for prediction-model reviews, with m* = n* = (m + n)/2 - 1:
    var(c) = c(1-c)[1 + n*(1-c)/(2-c) + m* c/(1+c)] / (m n), carried to the
    logit by the delta method, SE(logit c) = SE(c) / (c(1-c)). Their worked
    example (c = 0.67, 90 events, 843 non-events) gives 0.708 and 0.134.
    Hanley and McNeil's (1982) variance is the older alternative and differs by
    using the two group sizes separately.
    """
    if not 0.0 < auc < 1.0 or not n_events or not n_non_events or n_events < 1 or n_non_events < 1:
        return None
    star = (n_events + n_non_events) / 2.0 - 1.0
    var = auc * (1 - auc) * (1 + star * (1 - auc) / (2 - auc) + star * auc / (1 + auc)) / (n_events * n_non_events)
    if var <= 0:
        return None
    assumptions = [] if n_events > 10 else ["fewer than ten events, where Newcombe's approximation is poor"]
    return Derived(math.log(auc / (1 - auc)), math.sqrt(var) / (auc * (1.0 - auc)),
                   "Newcombe standard error from the event counts, on the logit scale", assumptions)


def fisher_z(r: float, n: float) -> Derived | None:
    if not -1.0 < r < 1.0 or not n or n <= 3:
        return None
    return Derived(math.atanh(r), 1.0 / math.sqrt(n - 3.0), "Fisher's z, SE 1/sqrt(n-3)")


def _cells(events_1: float, n_1: float, events_0: float, n_0: float) -> tuple[list[float], list[str]] | None:
    if min(n_1, n_0) <= 0 or not 0 <= events_1 <= n_1 or not 0 <= events_0 <= n_0:
        return None
    if (events_1 == 0 and events_0 == 0) or (events_1 == n_1 and events_0 == n_0):
        return None   # no information about the contrast (Cochrane §10.4.4.2)
    cells = [events_1, n_1 - events_1, events_0, n_0 - events_0]
    if any(c == 0 for c in cells):
        return [c + 0.5 for c in cells], ["0.5 added to each cell of a table with a zero cell"]
    return cells, []


def log_odds_ratio(events_1: float, n_1: float, events_0: float, n_0: float) -> Derived | None:
    got = _cells(events_1, n_1, events_0, n_0)
    if got is None:
        return None
    (a, b, c, d), assumptions = got
    return Derived(math.log(a * d / (b * c)), math.sqrt(1 / a + 1 / b + 1 / c + 1 / d),
                   "log odds ratio from the arms' event counts", assumptions)


def log_risk_ratio(events_1: float, n_1: float, events_0: float, n_0: float) -> Derived | None:
    got = _cells(events_1, n_1, events_0, n_0)
    if got is None:
        return None
    (a, b, c, d), assumptions = got
    n1, n0 = a + b, c + d
    return Derived(math.log((a / n1) / (c / n0)), math.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0),
                   "log risk ratio from the arms' event counts", assumptions)


def risk_difference(events_1: float, n_1: float, events_0: float, n_0: float) -> Derived | None:
    if min(n_1, n_0) <= 0 or not 0 <= events_1 <= n_1 or not 0 <= events_0 <= n_0:
        return None
    p1, p0 = events_1 / n_1, events_0 / n_0
    var = p1 * (1 - p1) / n_1 + p0 * (1 - p0) / n_0
    return Derived(p1 - p0, math.sqrt(var), "risk difference from the arms' event counts") if var > 0 else None


def mean_difference(m1: float, sd1: float, n1: float, m0: float, sd0: float, n0: float) -> Derived | None:
    if min(n1, n0) < 2 or sd1 < 0 or sd0 < 0 or (sd1 == 0 and sd0 == 0):
        return None
    return Derived(m1 - m0, math.sqrt(sd1 ** 2 / n1 + sd0 ** 2 / n0), "mean difference from the arms' means and SDs")


def hedges_g(m1: float, sd1: float, n1: float, m0: float, sd0: float, n0: float) -> Derived | None:
    """Hedges' g, the bias-corrected SMD, with its variance (Borenstein 2009, eq. 4.18-4.24)."""
    if min(n1, n0) < 2:
        return None
    pooled = math.sqrt(((n1 - 1) * sd1 ** 2 + (n0 - 1) * sd0 ** 2) / (n1 + n0 - 2))
    if pooled <= 0:
        return None
    d = (m1 - m0) / pooled
    j = 1.0 - 3.0 / (4.0 * (n1 + n0) - 9.0)
    var_d = (n1 + n0) / (n1 * n0) + d * d / (2.0 * (n1 + n0))
    return Derived(j * d, math.sqrt(j * j * var_d), "Hedges' g from the arms' means and SDs",
                   ["the SDs are pooled, assuming equal variances in the two arms"])


def mean_sd_from_quantiles(n: float, median: float, *, q1: float | None = None, q3: float | None = None,
                           minimum: float | None = None, maximum: float | None = None) -> Derived | None:
    """Estimated mean and SD from a median with its quartiles and/or range.

    Mean: Luo et al. 2018; SD: Wan et al. 2014. The result's ``value`` is the
    mean and ``se`` carries the **SD**. The estimates assume the underlying
    data are approximately normal, which a paper reporting a median often
    chose it precisely because they were not: the assumption is recorded.
    """
    if not n or n < 2:
        return None
    have_iqr = q1 is not None and q3 is not None and q3 >= q1
    have_range = minimum is not None and maximum is not None and maximum >= minimum
    if not (have_iqr or have_range):
        return None
    xi = 2.0 * normal_quantile((n - 0.375) / (n + 0.25))
    eta = 2.0 * normal_quantile((0.75 * n - 0.125) / (n + 0.25))
    if have_iqr and have_range:
        w1 = 2.2 / (2.2 + n ** 0.75)
        w2 = 0.7 - 0.72 / n ** 0.55
        mean = w1 * (minimum + maximum) / 2 + w2 * (q1 + q3) / 2 + (1 - w1 - w2) * median  # type: ignore[operator]
        sd = (maximum - minimum) / (2 * xi) + (q3 - q1) / (2 * eta)  # type: ignore[operator]
        how = "mean (Luo 2018) and SD (Wan 2014) from the median, quartiles and range"
    elif have_iqr:
        w = 0.7 + 0.39 / n
        mean = w * (q1 + q3) / 2 + (1 - w) * median  # type: ignore[operator]
        sd = (q3 - q1) / eta  # type: ignore[operator]
        how = "mean (Luo 2018) and SD (Wan 2014) from the median and quartiles"
    else:
        w = 4.0 / (4.0 + n ** 0.75)
        mean = w * (minimum + maximum) / 2 + (1 - w) * median  # type: ignore[operator]
        sd = (maximum - minimum) / xi  # type: ignore[operator]
        how = "mean (Luo 2018) and SD (Wan 2014) from the median and range"
    return Derived(mean, sd, how, ["the data are approximately normal, which a reported median may deny"])


def sd_from_se(se: float, n: float) -> float | None:
    return se * math.sqrt(n) if se > 0 and n and n > 0 else None


@dataclass
class Table2x2:
    tp: float
    fp: float
    fn: float
    tn: float

    def valid(self) -> bool:
        return all(isinstance(c, (int, float)) and c >= 0 for c in (self.tp, self.fp, self.fn, self.tn)) and (
            self.tp + self.fp + self.fn + self.tn) > 0


def diagnostic_measures(table: Table2x2) -> dict[str, Derived]:
    """Every accuracy measure a 2x2 table determines, on the logit scale, with SEs."""
    if not table.valid():
        return {}
    out: dict[str, Derived] = {}
    fractions = {"sensitivity": (table.tp, table.tp + table.fn), "specificity": (table.tn, table.tn + table.fp),
                 "ppv": (table.tp, table.tp + table.fp), "npv": (table.tn, table.tn + table.fn),
                 "accuracy": (table.tp + table.tn, table.tp + table.fp + table.fn + table.tn)}
    for key, (x, n) in fractions.items():
        if n > 0:
            derived = logit_proportion(x / n, n)
            if derived is not None:
                derived.how = f"{key} from the 2x2 table, binomial variance on the logit scale"
                out[key] = derived
    dor = log_odds_ratio(table.tp, table.tp + table.fn, table.fp, table.fp + table.tn)
    if dor is not None:
        dor.how = "log diagnostic odds ratio from the 2x2 table"
        out["diagnostic_odds_ratio"] = dor
    return out


def smd_to_log_odds_ratio(smd: float, se: float) -> Derived:
    """Chinn (2000): ln OR = SMD * pi / sqrt(3), and the same for its SE."""
    factor = math.pi / math.sqrt(3.0)
    return Derived(smd * factor, se * factor, "log odds ratio from an SMD (Chinn 2000)",
                   ["the underlying continuous outcome has a logistic distribution in both groups"])


def count_se(metric: Metric, value: float, n: float) -> Derived | None:
    """The logit-scale SE of a count-based proportion from its denominator."""
    if metric.scale != LOGIT or not metric.count_based:
        return None
    return logit_proportion(value, n)
