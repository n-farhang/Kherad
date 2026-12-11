# Title and abstract screening

Three evaluators assess each record independently and a reviewer decides.
The agreement between them is evidence about the criteria, not a vote.

There is a `planner` rather than an agent because screening iterates
records one at a time: the planner picks the next undecided record and the
`tool` assesses it, asking the three through `panel` at the same time.
`consensus` and `deliberation` are what happens when the three disagree.
`lookahead` assesses the next records -- their screeners, the quote check and,
where they disagree, their argument -- while this one is being written (`KHERAD_SCREENING_PARALLEL_RECORDS`, one by default); each record is
still written by its own step, so the ledger and the checkpoints are unchanged.

A screener judges the criteria one at a time -- met, not met, unclear,
absent -- with a verbatim quote for every judgement that claims something,
and does not decide the record. `verification` checks each quote against the
title and abstract and the decision is derived from the judgements that hold
up (`domain.eligibility.aggregate_screening`): one criterion shown to fail
excludes and is named; every inclusion criterion shown to be met includes;
anything else is uncertain. The rule is the one full text applies, so a
screener is never left to weigh four criteria met against one violated.
Before each judgement the screener writes one line of analysis -- what the
text says and how it relates to the criterion: a synonym, a subtype, a
broader term, or nothing (`REASONING_RULE` in the LLM module, shared with
full text). It is kept on the judgement and shown under the vote.

What an abstract leaves out is `unclear` or `absent`, never `not_met`, with one
exception the prompt states: a criterion naming what the study must be about
(its topic, objective, problem or condition). Every abstract says what its
study is about, so one about another subject shows that criterion fails, and
the screener answers `not_met` with the sentence that says so as its quote.
Judged `absent` instead, off-topic records passed on three uncertain votes:
100 of the 101 false includes with an abstract in a software-engineering
review. Details of a study --
its design, setting, measures -- stay `absent` when unmentioned.

Only the criteria an abstract can settle are asked. The protocol's
`fulltext_only_criteria` names the rest (peer-review status, a sub-model
reported separately, the recording setting), and `protocol` lists them to
the screener as settled later. They freeze with the criteria, because they
change what screening judged. `consensus` flags a record that a majority
included over a grounded exclusion vote.

Silence excludes in one case only. The protocol's `core_criteria` names the
inclusion criteria the review cannot do without -- its exposure, its
population -- each with the words a record about it would use. A screener
judging one of them `absent` is checked by searching the title and abstract
for those words (`domain.grounding.terms_present`): the record is excluded
only when there is an abstract and none of them is in it. The screener's word
alone never excludes on silence, and neither does the search alone. Such an
exclusion has no quote; it carries `absence_exclusion` and the protocol's
reason for it, and the judgement records any term that was found.

| File | Holds |
| --- | --- |
| `planner.py` | which record is screened next |
| `tool.py` | asking the three, verifying, recording the entry |
| `evaluator.py` | the model call, and the assembly of its prompt |
| `screening.prompt.yaml` | what the screeners are told |
| `verification.py` | checking each quote is in the record, and deriving the vote again |
| `protocol.py` | the criteria as screeners are shown them, and which wait for the full text |
| `panel.py` | asking the three at once |
| `deliberation.py` | the argument after a disagreement |
| `models.py` | the decision record and the exclusion vocabulary |
| `mock.py` | a heuristic screener for tests and demos |
