# Report facts

Each number and each study characteristic a report states, as a `Fact`: an
identifier, the value, the words a sentence prints for it, the studies it rests
on and where in the review's records it was read. The results narrative prints
a fact's text; a writer that is not that code refers to a fact by its
identifier and never types the number.

A fact that is absent is something the report has no business stating. The
builders apply the conditions -- a prediction interval only where the analysis
has one, a year range only where a study has a year -- and a renderer asks the
ledger whether the fact exists.

| File | Holds |
| --- | --- |
| `ledger.py` | `Fact`, the `Ledger` that holds a report's facts by identifier (one stated twice is an error), and how a number and an interval are printed |
| `selection.py` | the counts of the flow (`selection.<count>`) and the full-text exclusion reasons (`selection.excluded.<reason>`); a stage not reached is absent, a count not recorded in a flow that exists is zero |
| `studies.py` | one study's characteristics (`study.<id>.<name>`), what the set adds up to (`studies.count`, the years, `studies.design.<class>`, `studies.size_*`), and the design a study is counted under |
| `bias.py` | risk of bias per instrument (`bias.<instrument>.…`): the studies assessed, how many assessments received each overall judgement (worst first) and how often each domain was rated above low; `Judged`, one assessment as the builder takes it, and how many overall judgements were high or worse |
| `syntheses.py` | one synthesis group (`group.<id>.…`): the pooled estimate, intervals and heterogeneity with each subgroup test and sensitivity analysis, or the description of a group not pooled, or what its one study reported |

Pure rules: no I/O, nothing from a layer above the domain. Reading a study's
characteristics out of the state document is `agents/reporting/facts.py`.
