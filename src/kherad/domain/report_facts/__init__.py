"""The numbers a report states, each one named, with where it was read and whose it is.

A sentence of the results section says "the summary AUROC was 0.76 (95% CI 0.63
to 0.85)". Written straight from the synthesis record, nothing ties the printed
0.76 to the field it came from, and a writer that is not this code -- a model
asked to turn the same findings into prose -- has nothing to point at. So each
number a report may state is a `Fact`: an identifier, the value, the words a
sentence prints for it, the studies it rests on and the place in the review's
records it was read from. The results narrative prints a fact's `text`; a
writer refers to a fact by its `id` and never types the number.

A fact that is absent is a number the report has no business stating: the
builders apply the conditions (a prediction interval only where the analysis
has one), and a renderer asks the ledger whether the fact exists rather than
reading the record again.

One module per section of the results: `selection`, `studies`, `bias`,
`syntheses`. The counts in the paragraph on how risk of bias was assessed
(reports assessed, adjudicated, provisional) are still read by the narrative
directly.

Pure: no I/O, and nothing from a layer above the domain.
"""
from kherad.domain.report_facts.bias import Judged, at_high_risk, bias_facts
from kherad.domain.report_facts.ledger import Fact, Ledger, fmt, interval
from kherad.domain.report_facts.selection import FLOW_COUNTS, selection_facts
from kherad.domain.report_facts.studies import characteristics_facts, design_class, study_facts
from kherad.domain.report_facts.syntheses import group_facts, group_key, group_studies

__all__ = ["FLOW_COUNTS", "Fact", "Judged", "Ledger", "at_high_risk", "bias_facts", "characteristics_facts", "design_class",
           "fmt", "group_facts", "group_key", "group_studies", "interval", "selection_facts", "study_facts"]
