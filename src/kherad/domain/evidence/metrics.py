"""What a reported metric *is*, whatever the paper called it.

"AUC", "AUROC", "c-statistic" and "area under the receiver operating
characteristic curve" are one quantity; "UAR" and "balanced accuracy" are
another; "recall" is sensitivity. Grouping on the name a paper printed put
each of these in a group of its own, and so nothing was ever comparable. And
"94 %" and "0.84" are two accuracies on two scales: taking the mean of them is
arithmetic, not synthesis.

So every metric is read into one entry of a closed registry, which says
three things the synthesis needs:

* **the canonical name**, so that two studies are compared only when they
  report the same quantity, and never because two spellings happened to match;
* **the natural scale and its bounds**, so a percentage becomes a proportion
  once, visibly, and a value outside the bounds is refused rather than pooled;
* **the pooling scale** -- log for a ratio, logit for a proportion bounded in
  (0, 1), Fisher's z for a correlation, identity for a difference -- which is
  the scale on which the sampling distribution is approximately normal
  (Cochrane Handbook §6.3, §10.3; Debray et al., BMJ 2017, for the c-statistic
  on the logit scale).

A name this registry does not recognise is not guessed at. It keeps its own
spelling as its key, is never grouped with anything else, and the synthesis
says so.

The registry holds what health research and machine-learning evaluation report.
A review of anything else -- a converter's efficiency in per cent, a latency in
milliseconds -- reports measures it has no entry for, and every one of them was
set aside, so its synthesis had no groups. A review may therefore declare its own
metrics (``synthesis_strategy.metrics``): a name, its unit, and the other names it
goes by. A declared metric is not guessed at either: it is read as reported, on its
own scale, and grouped only with results the review said are the same measure in the
same unit. A declared name is read before the registry's, so a review that means
measurement precision by "precision" is not handed a positive predictive value.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

LOG, LOGIT, FISHER_Z, IDENTITY = "log", "logit", "fisher_z", "identity"


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    #: ratio, difference, proportion, discrimination, agreement, correlation, error, other
    family: str
    scale: str
    lower: float | None = None
    upper: float | None = None
    #: Whether a larger value is the better one; None where that depends on the
    #: outcome (a ratio of harm is not a ratio of benefit).
    higher_is_better: bool | None = None
    #: The value meaning "no effect", for counting directions without pooling.
    null: float | None = None
    #: A proportion of a count, whose standard error follows from the count.
    count_based: bool = False
    #: Its value moves with the prevalence of the condition in the sample, so two
    #: studies agreeing on it may be two studies of different populations.
    #: Pooled only when the reviewer says so.
    prevalence_dependent: bool = False
    note: str = ""
    #: The unit a metric the review declared is reported in; a result in another is not the same measure.
    unit: str = ""

    @property
    def proportion_scale(self) -> bool:
        return self.lower == 0.0 and self.upper == 1.0


def _m(key: str, label: str, family: str, scale: str, **kw) -> Metric:
    return Metric(key, label, family, scale, **kw)


_UNIT = {"lower": 0.0, "upper": 1.0}
REGISTRY: dict[str, Metric] = {m.key: m for m in (
    _m("odds_ratio", "Odds ratio", "ratio", LOG, lower=0.0, null=1.0),
    _m("diagnostic_odds_ratio", "Diagnostic odds ratio", "ratio", LOG, lower=0.0, null=1.0, higher_is_better=True),
    _m("risk_ratio", "Risk ratio", "ratio", LOG, lower=0.0, null=1.0),
    _m("hazard_ratio", "Hazard ratio", "ratio", LOG, lower=0.0, null=1.0),
    _m("rate_ratio", "Rate ratio", "ratio", LOG, lower=0.0, null=1.0),
    _m("ratio_of_means", "Ratio of means", "ratio", LOG, lower=0.0, null=1.0),
    _m("positive_likelihood_ratio", "Positive likelihood ratio", "ratio", LOG, lower=0.0, null=1.0, higher_is_better=True),
    _m("negative_likelihood_ratio", "Negative likelihood ratio", "ratio", LOG, lower=0.0, null=1.0, higher_is_better=False),
    _m("mean_difference", "Mean difference", "difference", IDENTITY, null=0.0),
    _m("standardised_mean_difference", "Standardised mean difference", "difference", IDENTITY, null=0.0),
    _m("risk_difference", "Risk difference", "difference", IDENTITY, lower=-1.0, upper=1.0, null=0.0),
    _m("regression_coefficient", "Regression coefficient", "difference", IDENTITY, null=0.0,
       note="comparable only where the covariates, exposure scale and outcome scale match"),
    _m("auroc", "AUROC / c-statistic", "discrimination", LOGIT, higher_is_better=True, null=0.5, **_UNIT),
    _m("c_index", "Concordance index (time-to-event)", "discrimination", LOGIT, higher_is_better=True, null=0.5, **_UNIT),
    _m("auprc", "AUPRC / average precision", "discrimination", LOGIT, higher_is_better=True, prevalence_dependent=True, **_UNIT,
       note="its value depends on prevalence, so studies of different prevalence are not directly comparable"),
    _m("accuracy", "Accuracy", "proportion", LOGIT, higher_is_better=True, count_based=True, prevalence_dependent=True, **_UNIT,
       note="its value depends on prevalence"),
    _m("balanced_accuracy", "Balanced accuracy / UAR", "proportion", LOGIT, higher_is_better=True, **_UNIT),
    _m("sensitivity", "Sensitivity / recall", "proportion", LOGIT, higher_is_better=True, count_based=True, **_UNIT),
    _m("specificity", "Specificity", "proportion", LOGIT, higher_is_better=True, count_based=True, **_UNIT),
    _m("ppv", "Positive predictive value / precision", "proportion", LOGIT, higher_is_better=True, count_based=True,
       prevalence_dependent=True, **_UNIT, note="its value depends on prevalence"),
    _m("npv", "Negative predictive value", "proportion", LOGIT, higher_is_better=True, count_based=True, prevalence_dependent=True, **_UNIT,
       note="its value depends on prevalence"),
    _m("f1", "F1 score", "proportion", LOGIT, higher_is_better=True, prevalence_dependent=True, **_UNIT,
       note="not a proportion of a count: a standard error cannot be derived from a sample size"),
    _m("proportion", "Proportion / prevalence", "proportion", LOGIT, count_based=True, **_UNIT),
    _m("kappa", "Cohen's kappa", "agreement", IDENTITY, lower=-1.0, upper=1.0, higher_is_better=True, null=0.0),
    _m("mcc", "Matthews correlation coefficient", "agreement", IDENTITY, lower=-1.0, upper=1.0, higher_is_better=True,
       null=0.0),
    _m("icc", "Intraclass correlation", "agreement", IDENTITY, lower=-1.0, upper=1.0, higher_is_better=True),
    _m("correlation", "Correlation coefficient", "correlation", FISHER_Z, lower=-1.0, upper=1.0, null=0.0),
    _m("r_squared", "R² / explained variance", "correlation", IDENTITY, lower=0.0, upper=1.0, higher_is_better=True),
    _m("mae", "Mean absolute error", "error", IDENTITY, lower=0.0, higher_is_better=False,
       note="in the outcome's units: comparable only where the outcome and its units match"),
    _m("rmse", "Root mean squared error", "error", IDENTITY, lower=0.0, higher_is_better=False,
       note="in the outcome's units: comparable only where the outcome and its units match"),
    _m("mse", "Mean squared error", "error", IDENTITY, lower=0.0, higher_is_better=False),
    _m("mape", "Mean absolute percentage error", "error", IDENTITY, lower=0.0, higher_is_better=False),
    _m("brier", "Brier score", "error", IDENTITY, lower=0.0, upper=1.0, higher_is_better=False),
    _m("calibration_slope", "Calibration slope", "other", IDENTITY, null=1.0),
    _m("observed_expected", "Observed:expected ratio", "ratio", LOG, lower=0.0, null=1.0),
    _m("mean", "Mean", "other", IDENTITY),
)}

#: Patterns tried in order, most specific first: "diagnostic odds ratio" before
#: "odds ratio", "balanced accuracy" before "accuracy", "precision-recall AUC"
#: before AUC, "negative predictive" before "predictive".
_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"diagnostic odds|\bdor\b", "diagnostic_odds_ratio"),
    (r"positive likelihood|\blr\s*\+|\bplr\b|\blr_?pos", "positive_likelihood_ratio"),
    (r"negative likelihood|\blr\s*-|\bnlr\b|\blr_?neg", "negative_likelihood_ratio"),
    (r"precision[- ]?recall|\bauprc\b|\bpr[- ]?auc\b|\bauc[- ]?pr\b|average precision|\bap\b", "auprc"),
    (r"c[- ]?index|harrell|concordance index|uno'?s c", "c_index"),
    (r"\bauroc\b|\broc[- ]?auc\b|\bauc[- ]?roc\b|area under|\bauc\b|c[- ]?statistic|\bc[- ]?stat\b|\broc\b",
     "auroc"),
    (r"balanced accuracy|unweighted average recall|\buar\b|\bbacc\b", "balanced_accuracy"),
    (r"negative predictive|\bnpv\b", "npv"),
    (r"positive predictive|\bppv\b|precision", "ppv"),
    # Not "hit rate" or "selectivity": a cache's hit rate is not a sensitivity, and a catalyst's
    # or a filter's selectivity is not a specificity. A review that means them declares them.
    (r"sensitivity|\brecall\b|true positive rate|\btpr\b|detection rate", "sensitivity"),
    (r"specificity|true negative rate|\btnr\b", "specificity"),
    # A word boundary before "f": "of score" and "self-score" are not an F1.
    (r"\bf1\b|\bf[- ]?score|\bf[- ]?measure|\bdice\b|\bf-1\b", "f1"),
    (r"accuracy|correctly classified|\bacc\b", "accuracy"),
    (r"matthews|\bmcc\b", "mcc"),
    (r"intraclass|\bicc\b", "icc"),
    (r"kappa", "kappa"),
    (r"r[- ]?squared|\br2\b|\br²|coefficient of determination|explained variance", "r_squared"),
    (r"root mean squared?|\brmse\b|\brmsd\b", "rmse"),
    (r"mean absolute percentage|\bmape\b", "mape"),
    (r"mean absolute error|\bmae\b", "mae"),
    (r"mean squared error|\bmse\b", "mse"),
    (r"brier", "brier"),
    (r"calibration slope", "calibration_slope"),
    (r"observed[- /:]*(?:to[- ])?expected|\bo\s*[:/]\s*e\b", "observed_expected"),
    # "Hazard" alone is a reliability engineer's hazard rate as often as a ratio of two.
    (r"hazard ratio|hazards ratio|\bhr\b|\bahr\b", "hazard_ratio"),
    (r"incidence rate ratio|rate ratio|\birr\b", "rate_ratio"),
    (r"odds|\bor\b|\baor\b", "odds_ratio"),
    (r"risk ratio|relative risk|\brr\b|prevalence ratio", "risk_ratio"),
    (r"ratio of means", "ratio_of_means"),
    (r"risk difference|absolute risk (?:reduction|difference)|\brd\b", "risk_difference"),
    (r"standardi[sz]ed mean|\bsmd\b|hedges|cohen'?s d|\bd\b|\bg\b", "standardised_mean_difference"),
    (r"mean difference|\bmd\b|\bwmd\b|difference in means", "mean_difference"),
    (r"pearson|spearman|correlation|\brho\b|\br\b", "correlation"),
    (r"\bbeta\b|\bβ\b|regression coefficient|\bb coefficient", "regression_coefficient"),
    # "Percentage" names a unit, not a measure: a 35 % improvement in efficiency is not a probability.
    (r"prevalence|proportion", "proportion"),
)


def _text(name: object) -> str:
    text = str(name or "").strip().lower()
    return re.sub(r"[_\s]+", " ", text)


#: The prefix of a declared metric's key, as ``unrecognised:`` is of a name nobody declared.
DECLARED = "declared:"
#: The metrics the review at hand declared: by key, and by each name they go by. Set for the
#: length of one synthesis (``declared_metrics``), so the registry stays what every review shares.
_BY_KEY: ContextVar[dict[str, Metric]] = ContextVar("declared_metrics_by_key", default={})
_BY_NAME: ContextVar[dict[str, Metric]] = ContextVar("declared_metrics_by_name", default={})


def declared_metric(entry: dict[str, Any]) -> Metric:
    """One of a review's own metrics, as ``synthesis_strategy.metrics`` holds it, on the scale it is reported on."""
    name, unit = " ".join(str(entry["name"]).split()), " ".join(str(entry.get("unit") or "").split())
    return Metric(DECLARED + _text(name).replace(" ", "_"), f"{name} ({unit})" if unit else name, "other", IDENTITY,
                  lower=entry.get("lower"), upper=entry.get("upper"), higher_is_better=entry.get("higher_is_better"),
                  unit=unit)


@contextmanager
def declared_metrics(entries: object) -> Iterator[None]:
    """Read metric names as the review declared them, for as long as its synthesis is being made or shown."""
    by_key: dict[str, Metric] = {}
    by_name: dict[str, Metric] = {}
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and str(entry.get("name") or "").strip():
            metric = declared_metric(entry)
            by_key[metric.key] = metric
            for name in (entry["name"], *(entry.get("aliases") or [])):
                by_name.setdefault(_text(name), metric)
    tokens = _BY_KEY.set(by_key), _BY_NAME.set(by_name)
    try:
        yield
    finally:
        _BY_KEY.reset(tokens[0])
        _BY_NAME.reset(tokens[1])


def metric_of_key(key: object) -> Metric | None:
    """The metric a stored key names: the registry's, or one the review declared."""
    return REGISTRY.get(str(key)) or _BY_KEY.get().get(str(key))


def same_unit(metric: Metric, units: object) -> bool:
    """Whether a result is in a declared metric's unit; one that states no unit is taken to be."""
    given = _text(units).replace(" ", "")
    return not metric.unit or not given or given == _text(metric.unit).replace(" ", "") or (
        {given, _text(metric.unit)} <= {"%", "percent", "percentage", "per cent", "pct"})


def canonical_metric(name: object) -> Metric | None:
    """The registry entry a reported metric name denotes, or None."""
    text = _text(name)
    if not text:
        return None
    if text in _BY_NAME.get():
        return _BY_NAME.get()[text]
    key = text.replace(" ", "_")
    if key in REGISTRY:
        return REGISTRY[key]
    for pattern, target in _PATTERNS:
        if re.search(pattern, text):
            return REGISTRY[target]
    return None


def metric_key(name: object) -> str:
    """The canonical key, or the reported name itself, marked as unrecognised."""
    metric = canonical_metric(name)
    if metric is not None:
        return metric.key
    text = _text(name)
    return f"unrecognised:{text}" if text else ""


#: The words that name how well something was measured rather than what was:
#: a performance metric, and an error or loss. An outcome named with only these
#: ("Sensitivity", "Positive predictive value", "Training error") names no outcome.
_METRIC_PHRASES = re.compile(
    r"\b(?:area under (?:the )?(?:receiver operating characteristic |roc |precision[- ]recall )?(?:curve)?|"
    r"au-?roc|auprc|roc[- ]auc|auc|roc|c[- ]?statistic|c[- ]?index|"
    r"balanced accuracy|unweighted average recall|uar|accuracy|sensitivity|specificity|recall|precision|"
    r"(?:positive|negative) predictive values?|ppv|npv|true (?:positive|negative) rates?|false (?:positive|negative) rates?|"
    r"f1(?:[- ]score)?|f[- ]?(?:score|measure)|matthews correlation coefficient|mcc|cohen'?s kappa|kappa|"
    r"(?:root )?mean (?:absolute|squared) (?:percentage )?error|rmse|mae|mse|mape|brier score|"
    r"(?:odds|hazard|risk|rate|likelihood) ratios?|relative risk|correlation coefficient|r[- ]squared|"
    r"error rates?|errors?|loss)\b", re.I)
#: Words that only qualify a metric: stripped with it, never on their own.
_METRIC_QUALIFIERS = re.compile(
    r"\b(?:training|testing|test|validation|average|mean|out[- ]of[- ]bag|overall|model|values?|curve|scores?|"
    r"rates?|performance|of|for|the|in|on|a|an|and|with|by)\b", re.I)


def outcome_without_metric(name: object) -> str | None:
    """An outcome's name with the metric taken out of it, or None if nothing else was named.

    An extractor asked for a study's outcomes often returns its metrics
    instead: "Sensitivity", "Specificity" and "Accuracy" as three outcomes of a
    study whose one outcome was depression. Grouped by those names, a synthesis
    compares a sensitivity with a sensitivity of a different disease. So:
    "Depression classification accuracy" reads as "Depression classification",
    "F1 score for T2D classification" as "T2D classification", and
    "Sensitivity" -- or "Area under ROC curve", or "Training error" -- as no
    outcome at all, which the caller replaces with the study's own.

    A name with no metric word in it is returned unchanged, qualifiers and all:
    "Mean activity" is a measurement, and "validation cohort mortality" an outcome.
    """
    text = " ".join(str(name or "").split())
    if not text or not _METRIC_PHRASES.search(text):
        return text or None
    rest = _METRIC_QUALIFIERS.sub(" ", _METRIC_PHRASES.sub(" ", text))
    rest = re.sub(r"\s+", " ", re.sub(r"[()\[\],:;/-]+", " ", rest)).strip()
    return rest if re.search(r"[A-Za-z]{2,}", rest) else None


def field_metric(name: str) -> Metric | None:
    """The metric a *field name* denotes, read strictly.

    A metric's name inside a sentence is read leniently (:func:`canonical_metric`);
    a field's name is not, because "risk_factor_or_exposure" contains "or" and is
    not an odds ratio. A field is a metric only when its whole name is one,
    allowing one trailing word ("hazard_ratio", "f1_score").
    """
    text = re.sub(r"[_\s]+", " ", str(name or "").strip().lower())
    if text in _BY_NAME.get():
        return _BY_NAME.get()[text]
    if text.replace(" ", "_") in REGISTRY:
        return REGISTRY[text.replace(" ", "_")]
    for pattern, key in _PATTERNS:
        if re.fullmatch(rf"(?:{pattern})(?:\s+\w+)?", text):
            return REGISTRY[key]
    return None


@dataclass(frozen=True)
class Unified:
    value: float
    transformation: str
    assumptions: tuple[str, ...]


def unify_value(metric: Metric, value: float, units: object = None) -> Unified | None:
    """``value`` on the metric's natural scale, or None if it cannot lie on it.

    A percentage becomes a proportion. A proportion-scale value above 1 with
    no unit is read as a percentage *only* when it could not be anything else
    (1 < v <= 100), and the reading is recorded; anything larger is refused.
    """
    if not math.isfinite(value):
        return None
    unit = str(units or "").strip().lower()
    percent = unit in {"%", "percent", "percentage", "per cent", "pct"}
    assumptions: list[str] = []
    transformation = "as reported"
    if metric.proportion_scale or (metric.lower == -1.0 and metric.upper == 1.0 and percent):
        if percent:
            value, transformation = value / 100.0, "percentage to proportion"
        elif metric.proportion_scale and 1.0 < value <= 100.0 and not unit:
            value, transformation = value / 100.0, "percentage to proportion"
            assumptions.append(f"a {metric.label} of {value * 100:g} with no unit was read as a percentage")
    if metric.lower is not None and value < metric.lower:
        return None
    if metric.upper is not None and value > metric.upper:
        return None
    return Unified(value, transformation, tuple(assumptions))


def to_pooling_scale(metric: Metric, value: float) -> float | None:
    """The value on the scale it is combined on, or None where it has no finite image."""
    if metric.scale == LOG:
        return math.log(value) if value > 0 else None
    if metric.scale == LOGIT:
        return math.log(value / (1.0 - value)) if 0.0 < value < 1.0 else None
    if metric.scale == FISHER_Z:
        return math.atanh(value) if -1.0 < value < 1.0 else None
    return value


def from_pooling_scale(metric: Metric, value: float) -> float:
    if metric.scale == LOG:
        return math.exp(value)
    if metric.scale == LOGIT:
        return 1.0 / (1.0 + math.exp(-value))
    if metric.scale == FISHER_Z:
        return math.tanh(value)
    return value
