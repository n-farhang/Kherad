"""Inverse-variance pooling, heterogeneity, and the test for subgroup differences.

Pure arithmetic on ``(estimate, standard error)`` pairs already on the pooling
scale. Choices, each the current recommendation rather than the historical
default:

* **tau² by REML** (Viechtbauer 2005, the fixed-point equation), with
  DerSimonian-Laird and Paule-Mandel available. DL is the estimator most
  software shipped with and the one most known to underestimate tau² when
  studies are few (Veroniki et al., Res Synth Methods 2016; Cochrane Handbook
  v6.5 §10.10.4).
* **Hartung-Knapp-Sidik-Jonkman interval** for the random-effects mean, with
  t on k-1 degrees of freedom, where k > 2 and tau² > 0 -- RevMan's rule
  (Cochrane Handbook v6.5 §10.10.4.4); otherwise the Wald interval, and the
  pool says why. With two studies t has one degree of freedom and widens
  the interval twelve-fold, so two trials that agree would read as no
  evidence. A z interval around a DL estimate from five
  studies is too narrow roughly as often as it is right (IntHout et al., BMC
  Med Res Methodol 2014). The *ad hoc* variant is used -- the HKSJ scaling
  is never allowed below 1 -- so the interval can widen the standard one but
  never narrow it (Röver et al., BMC Med Res Methodol 2015; Jackson et al.,
  Stat Med 2017).
* **A prediction interval** where k >= 3, mu ± t_{k-2} sqrt(tau² + SE²)
  (Higgins, Thompson & Spiegelhalter, JRSS A 2009): what the next study's
  effect is expected to be, which with heterogeneity is the honest summary.
* **The test for subgroup differences** is a Q test between subgroup
  estimates each pooled with its own tau² (Borenstein & Higgins, Prev Sci
  2013; RevMan's method). It compares groups of studies, so it is
  observational even inside a review of trials, and says so.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from statistics import median
from typing import Any, Sequence

from kherad.domain.evidence.distributions import chi2_sf, normal_quantile, normal_sf, t_cdf, t_quantile
from kherad.domain.evidence.metrics import Metric, from_pooling_scale

TAU2_ESTIMATORS = ("REML", "DL", "PM")


@dataclass
class Pooled:
    method: str
    k: int
    estimate: float
    se: float
    ci: list[float]
    p_value: float
    q: float
    df: int
    q_p_value: float | None
    i2_percent: float
    tau2: float
    tau: float
    tau2_estimator: str | None
    interval_method: str
    weights_percent: list[float]
    prediction_interval: list[float] | None = None
    notes: list[str] = field(default_factory=list)

    def natural(self, metric: Metric) -> dict[str, Any]:
        """The result with estimate and intervals back on the metric's own scale."""
        back = lambda v: from_pooling_scale(metric, v)  # noqa: E731
        out = asdict(self)
        out["pooling_scale"] = metric.scale
        out["estimate_natural"] = back(self.estimate)
        out["ci_natural"] = [back(v) for v in self.ci]
        if self.prediction_interval:
            out["prediction_interval_natural"] = [back(v) for v in self.prediction_interval]
        return out


def _fixed(y: Sequence[float], v: Sequence[float], tau2: float = 0.0) -> tuple[float, float, list[float]]:
    w = [1.0 / (vi + tau2) for vi in v]
    total = sum(w)
    mu = sum(wi * yi for wi, yi in zip(w, y)) / total
    return mu, total, w


def cochran_q(y: Sequence[float], v: Sequence[float]) -> float:
    mu, _, w = _fixed(y, v)
    return sum(wi * (yi - mu) ** 2 for wi, yi in zip(w, y))


def tau2_dl(y: Sequence[float], v: Sequence[float]) -> float:
    _, total, w = _fixed(y, v)
    q = cochran_q(y, v)
    c = total - sum(wi * wi for wi in w) / total
    return max(0.0, (q - (len(y) - 1)) / c) if c > 0 else 0.0


def tau2_reml(y: Sequence[float], v: Sequence[float], *, iterations: int = 500, tol: float = 1e-10) -> float:
    tau2 = tau2_dl(y, v)
    for _ in range(iterations):
        mu, total, w = _fixed(y, v, tau2)
        w2 = sum(wi * wi for wi in w)
        new = sum(wi * wi * ((yi - mu) ** 2 - vi) for wi, yi, vi in zip(w, y, v)) / w2 + 1.0 / total
        new = max(0.0, new)
        if abs(new - tau2) < tol:
            return new
        tau2 = new
    return tau2


def tau2_pm(y: Sequence[float], v: Sequence[float], *, iterations: int = 200) -> float:
    """Paule-Mandel: the tau² at which the generalised Q equals k - 1."""
    k = len(y)

    def excess(t2: float) -> float:
        mu, _, w = _fixed(y, v, t2)
        return sum(wi * (yi - mu) ** 2 for wi, yi in zip(w, y)) - (k - 1)

    if excess(0.0) <= 0:
        return 0.0
    low, high = 0.0, max(1.0, max(v) * 10)
    while excess(high) > 0:
        high *= 2.0
    for _ in range(iterations):
        mid = (low + high) / 2.0
        if excess(mid) > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def pool(estimates: Sequence[tuple[float, float]], *, random_effects: bool = True, tau2_estimator: str = "REML",
         hksj: bool = True, level: float = 95.0) -> Pooled:
    """Pool ``(estimate, SE)`` pairs on the pooling scale."""
    if len(estimates) < 2:
        raise ValueError("at least two independent estimates are required")
    if any(not (se > 0 and math.isfinite(se) and math.isfinite(y)) for y, se in estimates):
        raise ValueError("every estimate needs a finite value and a positive standard error")
    y = [float(e) for e, _ in estimates]
    v = [float(se) ** 2 for _, se in estimates]
    k = len(y)
    q = cochran_q(y, v)
    df = k - 1
    i2 = max(0.0, (q - df) / q) * 100.0 if q > 0 else 0.0
    notes: list[str] = []
    estimator = tau2_estimator.upper() if random_effects else None
    if random_effects:
        tau2 = {"DL": tau2_dl, "PM": tau2_pm}.get(estimator or "", tau2_reml)(y, v)
    else:
        tau2 = 0.0
    mu, total, w = _fixed(y, v, tau2)
    se = math.sqrt(1.0 / total)
    alpha_half = 0.5 + level / 200.0
    if random_effects and hksj and (k < 3 or tau2 <= 0.0):
        # RevMan offers the adjustment only where tau² > 0 and k > 2 (Cochrane
        # Handbook v6.5 §10.10.4.4). With two studies its t has one degree of
        # freedom, 12.7 standard errors either side: two trials that agree read
        # as no evidence at all.
        hksj = False
        notes.append("Wald interval: the Hartung-Knapp-Sidik-Jonkman adjustment is applied only with more than "
                     "two studies and tau² above zero (Cochrane Handbook §10.10.4.4)"
                     + (", and with two studies tau² is barely estimable" if k < 3 else ""))
    if random_effects and hksj:
        q_star = sum(wi * (yi - mu) ** 2 for wi, yi in zip(w, y)) / df
        scale = max(1.0, q_star)
        if q_star < 1.0:
            notes.append("HKSJ scaling below 1 truncated to 1 (ad hoc variant), so the interval is not narrower "
                         "than the standard one")
        se_used = se * math.sqrt(scale)
        crit = t_quantile(alpha_half, df)
        stat = mu / se_used
        p_value = 2.0 * (1.0 - t_cdf(abs(stat), df))
        interval_method = f"Hartung-Knapp-Sidik-Jonkman (t, {df} df)"
    else:
        se_used, crit = se, normal_quantile(alpha_half)
        p_value = 2.0 * normal_sf(abs(mu / se))
        interval_method = "Wald (normal)"
    if k < 5 and random_effects:
        notes.append(f"only {k} studies: tau² is poorly estimated and the random-effects interval is wide by design")
    prediction = None
    if random_effects and k >= 3:
        half = t_quantile(alpha_half, k - 2) * math.sqrt(tau2 + se * se)
        prediction = [mu - half, mu + half]
    return Pooled(
        method="random_effects" if random_effects else "fixed_effect", k=k, estimate=mu, se=se_used,
        ci=[mu - crit * se_used, mu + crit * se_used], p_value=p_value, q=q, df=df,
        q_p_value=chi2_sf(q, df) if df > 0 else None, i2_percent=i2, tau2=tau2, tau=math.sqrt(tau2),
        tau2_estimator=estimator, interval_method=interval_method,
        weights_percent=[100.0 * wi / total for wi in w], prediction_interval=prediction, notes=notes)


def subgroup_difference(subgroups: dict[str, tuple[float, float]]) -> dict[str, Any] | None:
    """Q-between for subgroup estimates ``{label: (estimate, SE)}`` pooled separately."""
    items = [(label, e, se) for label, (e, se) in subgroups.items() if se and se > 0]
    if len(items) < 2:
        return None
    y = [e for _, e, _ in items]
    v = [se * se for _, _, se in items]
    q = cochran_q(y, v)
    df = len(items) - 1
    i2 = max(0.0, (q - df) / q) * 100.0 if q > 0 else 0.0
    return {"q_between": q, "df": df, "p_value": chi2_sf(q, df), "i2_percent": i2,
            "subgroups": [label for label, _, _ in items],
            "caution": "a comparison between groups of studies, not within them: observational, and prone to "
                       "confounding by any other way the groups differ"}


def leave_one_out(estimates: Sequence[tuple[float, float]], labels: Sequence[str], **options: Any) -> list[dict[str, Any]]:
    """The pooled estimate with each study left out in turn: which single study moves it."""
    if len(estimates) < 3:
        return []
    out = []
    for index, label in enumerate(labels):
        rest = [e for i, e in enumerate(estimates) if i != index]
        result = pool(rest, **options)
        out.append({"omitted": label, "estimate": result.estimate, "ci": result.ci, "i2_percent": result.i2_percent})
    return out


def describe(values: Sequence[float], *, null: float | None = None) -> dict[str, Any]:
    """Summary statistics for a group that is not pooled (SWiM, Campbell et al., BMJ 2020).

    The median and the interquartile range of the estimates, their range, and,
    where the metric has a null value, how many lie on each side of it. The
    mean of estimates from studies of different size is not reported: it
    weights a study of ten the same as a study of ten thousand.
    """
    data = sorted(float(x) for x in values if isinstance(x, (int, float)) and math.isfinite(x))
    if not data:
        return {"k": 0}
    out: dict[str, Any] = {"k": len(data), "median": median(data), "min": data[0], "max": data[-1]}
    if len(data) >= 4:
        half = len(data) // 2
        lower, upper = data[:half], data[-half:]
        out["iqr"] = [median(lower), median(upper)]
    if null is not None:
        out["direction"] = {"above_null": sum(x > null for x in data), "below_null": sum(x < null for x in data),
                            "at_null": sum(x == null for x in data), "null": null}
    return out
