# Risk of bias

Assesses each included report under every framework the protocol selected
that its design fits, each separately and on its own domains
(`tool.applicable_frameworks`): an instrument is applied to the designs it was
built for, so a cohort study is not put in a RoB 2 table because RoB 2 was
selected. With none selected, every framework the design fits. A design that
says it was not randomised is read as such first, and "trial" alone names no
instrument (`tool.designed_for`). When nothing fits -- or the design is unknown
and the protocol selected several -- the protocol's fallback applies, else a
reviewer chooses. A framework a reviewer set for one report limits that report
to it. Human and automated adjudications are recorded apart -- an
unattended run must not report a table as adjudicated that nobody read -- and
each framework is adjudicated on its own.

A report's entry keeps every framework's assessment under `assessments`, and
repeats the first one's fields at the top so a reader that knows one framework
reads one; `not_applicable` names the selected frameworks it was not assessed
under (its design does not fit them, or a reviewer chose another). `domain.state.document.assessments_by_framework` reads either shape.
`agents.synthesis.tables.risk_of_bias_tables` makes one table per framework,
listing every assessed report and marking where a framework does not apply.

RoB 2 (`randomized_trials`) is asked as its signalling questions, each answered
Y, PY, PN, N or NI with the quote it rests on, and each domain's level is
derived from the answers by the guidance's algorithm (`rob2.judge`), not given
by the model. An answer is unsupported when its quote is not in the paper, or
when it is a favourable answer the report must state (`rob2.MUST_QUOTE`: a
random sequence, concealment, blinding, an ITT analysis, near-complete data, a
pre-specified plan) given with no quote. It is kept as given and marked, the
domain is flagged for a reviewer, and its level is the worse of the answers as
given and the unsupported ones read as NI (`rob2.judge_checked`): the check
can raise a level, never lower it. Reading them as NI alone lowered a correct
"Yes, the measure was inappropriate" whose quote missed by a comma to low. The
other frameworks follow the same rule: a quote not found makes a domain
unclear unless it was judged high. Asked for a level with only a domain's name, the assessor put
most domains in the middle for details RoB 2 does not ask about; the other
frameworks are still asked for a level per domain.

Cochrane RoB 1.0 (`randomized_trials_rob1`) is applied only where the protocol
selects it (`RiskBiasFramework.opt_in`): it suits the same designs as RoB 2, and a
review that selects neither is assessed with the current tool alone, not with both.
Most published Cochrane reviews judged their trials with it, so a judgement made
with it can be set beside theirs without mapping one tool's domains onto the
other's. It has no signalling questions or algorithm: each of its seven domains is
judged low, high or unclear by the Handbook's criteria (5.1, Table 8.5.d), given in
its own prompt file (`risk_bias_rob1.prompt.yaml`, version recorded after the
assessor's), with the same quote rule as the other
frameworks; a level outside its three, such as "some concerns", is unclear.

QUADAS-2 (`diagnostic_prediction`, version 2.0) is applied as the published tool
(Whiting 2011). Its eleven signalling questions are asked, each answered yes, no
or unclear with the quote it rests on, in its own prompt file
(`risk_bias_quadas2.prompt.yaml`, version recorded after the assessor's). The
tool gives no algorithm for a domain's level and leaves the rule to review
authors; the one fixed here (`quadas2.judge`) is every question yes: low; any
no: high; otherwise unclear. "If a threshold was used, was it pre-specified?"
may be not applicable; no other question may. A "yes" must be quoted, and an
answer whose quote is not in the paper is unsupported: the answer is kept and
marked, and the level is the worse of the answers as given and the unsupported
ones read as unclear (`quadas2.judge_checked`). Its concerns about applicability
(patient selection, index test, reference standard) are asked as levels against
the review's research question, and are kept under the assessment's
`applicability`, apart from `items`: they are not risk of bias, and no overall
judgement, table or sensitivity analysis reads them yet. With no research
question the assessor is told to judge them unclear. Until 2.0 this instrument
was an adaptation asked for a level on each domain's name; an assessment made
then keeps its version.

RoB 2 has a variant for cluster-randomized trials (RoB 2 CRT, 18 March 2021),
which adds domain 1b (individuals identified or recruited after the clusters
were randomized) and splits 2.1, 3.1 and 4.3, and a preliminary one for
crossover trials (18 March 2021), which adds domain S (period and carryover
effects) and question 5.4. A randomized report's design picks the variant
(`rob2.variant_for`: cluster or stepped-wedge, else crossover, else the main
tool); its questions are assembled from per-domain prompt pieces, its
algorithms are `rob2.VARIANTS`, and the assessment records `variant`. A domain
a variant leaves alone is asked and judged as the main tool's.

RoB 2 judges a result, not a trial: domains 3 to 5 (missing data, blinded
assessment, selection of the result) are an outcome's own. Where the protocol
declares the review's outcomes (`synthesis_strategy.outcomes`), a trial is
assessed once for each it reports, kept under the assessment's `outcomes`; the
report's own `items` are each domain's worst over them, marked with the
outcome, so a reader that knows one judgement per report never reads a better
one than an outcome has. With none declared, or none reported, the trial's
primary outcome is assessed. Every RoB 2 assessment names the outcome and the
numerical result it judged, and the result is checked against the paper. The
synthesis reads a group's own outcome (`synthesis.risk.for_outcome`), and the
RoB 2 table has a row per outcome. A reviewer still adjudicates the report as
a whole, and that adjudication stands for every outcome.

Two assessors judge every domain, each independently, where a second model is
available (`risk_bias_second_model`, else the first screening model that differs
from the first assessor's; the same model twice is not two). Where they agree
the judgement stands; where they differ the worse is kept, both are recorded
under `judgments`, the domain is uncertain and a reviewer who adjudicates is
asked (`tool._reconciled`). The second's own assessment is kept under
`second_assessment`. With one model the methods text says one assessor judged.

A reviewer's adjudication is not lost to the machinery: a live report assessed
again keeps the reviewer's adjudication of each instrument, marked
`reassessed_after_adjudication`, is not asked about again, and the stage warns
(`tool._keep_adjudications`); a reset or a change of framework starts afresh.
A rejected assessment is reset, so after the review resumes it is assessed and
asked about again (`application.orchestrator.risk_of_bias_decided`). Where risk
of bias is a reviewer's checkpoint the phase cannot be approved while a report
with uncertain domains waits for one (`domain.execution.risk_of_bias_awaiting_reviewer`).

Where a trial's report prints exactly one ClinicalTrials.gov number, its record
is read beside the report (`registry.py`, an `ExternalService` configured in
`defaults.yaml`, injected so no test reaches the network) and RoB 2's 5.1 is
answered against the outcomes it lists. The API serves the record's current
version, so its dates go with it: first posted against the study start
(prospective or not), last updated against primary completion (possibly edited
after the results). A quote from the record is checked in the record. A
protocol or analysis plan posted with it is named, not read; other registries
are found but not read.

An assessment records what it read (`sources`, by the guidance's names) and
whether the report was cut at the length the assessor reads (`truncated`).
Only the report is read: retrieval finds a trial's registration number but not
its record or protocol, so 5.1 -- was the result analysed as a plan said? --
cannot be answered yes. A yes is kept, marked and read as NI
(`rob2.NEEDS_SOURCE`), and the methods text says no plan was consulted.

So RoB 2, RoB 1.0 and QUADAS-2 are applied as the published instruments. The other three are
`adapted` from ROBINS-I, ROBIS and PROBAST: each framework's
`adaptation` says what it leaves out of the published tool (signalling
questions, algorithm, judgement scale, applicability, and for three of them
the tool's own domains), and every reader -- the protocol page, the tables,
the methods text -- calls it "adapted from" the tool, never the tool.

| File | Holds |
| --- | --- |
| `agent.py` | which report is assessed next, and under which frameworks |
| `tool.py` | the framework catalogue, which frameworks a report is assessed under, and assessing under each |
| `evaluator.py` | the model call, and the assembly of its prompt |
| `rob2.py` | RoB 2's signalling questions and the published algorithm from their answers to each domain's level |
| `risk_bias.prompt.yaml` | what the assessor is told |
| `risk_bias_rob1.prompt.yaml` | what Cochrane RoB 1.0 adds: its rules and the Handbook's criteria |
| `quadas2.py` | QUADAS-2's signalling questions, the rule from their answers to each domain's level, and the check of each answer against the paper |
| `risk_bias_quadas2.prompt.yaml` | what QUADAS-2 asks: its rules, signalling questions and applicability judgements |
| `registry.py` | a trial's ClinicalTrials.gov record: finding its number in the report, fetching it, and what the assessor is given of it |
| `verification.py` | checking a quoted span is really in the paper |
