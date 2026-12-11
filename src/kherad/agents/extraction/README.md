# Data extraction

Collects the fields the protocol asks for from each included report, and
records where two evaluators disagree rather than picking one.

No agent of its own: the full-text agent drives this phase, because what
is extracted depends on what was found eligible. `relational` is the
arms/outcomes/results form that makes pooling reachable, and the default
whenever a model extracts.

The model copies numbers and never computes one. The relational prompt asks
for every result: every outcome, model, subgroup, time point and arm, from the
text and the tables. It also asks for each arm's role, so the direction of a
contrast is never a guess, and it keeps a "±" that is an SD out of the SE
field. An outcome is what was measured, never the metric it was measured with: an
outcome named "Sensitivity" is a conflict, and the synthesis reads the study's own
outcome in its place (`domain/evidence/metrics.outcome_without_metric`). `relational.validate` checks that each result's quote prints the
numbers taken from it, and that a 2x2 table and a median with its quartiles
are internally consistent. The synthesis (`agents/synthesis/results.py`)
turns what was copied into effects and standard errors.

With `KHERAD_VISION_TABLES=1` the pages of a PDF that hold tables or captioned
figures are also read as images by a vision model (`infrastructure/vision.py`)
and appended to what the extractor reads, after a marker. A value whose quoted
evidence is found only there is verified against that transcription and marked
`verification.source = "vision"`, and the report lists it in
`evidence_from_vision`: it is checked, but against a model's reading of a page
image rather than the PDF's own text.

`verification.check_relational_quotes` asks two questions of every quote in a
relational extraction: is it in the paper (`domain/grounding.span_grounding`,
which also finds a table row quoted without its cell bars, and says so), and, for a result, is it this study's. A
result whose quote cites another work -- a row of the paper's comparison with
prior studies, "Kulam [12] LSTM 82.00" -- is listed in
`verification.cites_other_study`, and the synthesis sets it aside rather than
pooling another paper's number as this one's.

A quote that is not in the paper is asked for once more (`requote.py`): the
model is shown each one and asked for the passage as the paper prints it. A new
quote is kept only when it is in the paper and prints the numbers taken from it,
so a number the paper never printed cannot pass by being re-quoted from a
sentence without it; that quote keeps failing for a person to check. The items
re-quoted are listed under `structured.requoted`.

An extraction made under an older rule keeps its old verdicts. `kherad
recheck-quotes <review>` (`application/quote_recheck.py`) re-reads each stored
report's document exactly as extraction read it, never calling a model, and
records one provenance event per report whose verdicts change
(`verification.recheck_entry`). Verdicts only move up, values are not
re-extracted, and a report whose document changed since it was extracted is
skipped. Re-run the synthesis afterwards for its tables and warnings.

A protocol may declare fields that repeat together (`extraction_schema.groups`,
e.g. a parameter's type, value and interval). The field extractor gives one value
per field, which recorded one parameter of a paper that estimated six; for each
group it gave a value in, `extract_rows` then asks for every instance the report
states, one row each, and the result's `rows` holds them as
`{group: [{field: {value, units, evidence_span}}]}`. A group the fields left empty
is not asked. `verification.check_row_quotes` checks each row's quotes the way a
field's are checked. The rows add to the fields; the fields, and every reader of
them, are unchanged. A model often writes a row the shorter way, each field a bare
value and one quote for the row; such a value is kept with the row's quote, and an
answer with rows of which none can be read is a conflict, never an empty group.

What counts as one row is the review's rule, and a definition may name a group to
say it (`extraction_schema.definitions`, keyed by the group): one review wants a
fatality rate for every age band a paper tabulates, another the overall one. Only
the row extractor is told it, as "What one row is", and it overrides the general
rule of a row for every instance.

A protocol may also give a field the values it can take (`extraction_schema.choices`,
e.g. a population group from a codebook's list). Such a field is coded: it holds one
of its options, written as the protocol writes it. Free text never agrees with a
codebook, so without options two extractions of the same population are two
strings. The field extractor is told the options and the tool names an answer
outside them (`verification.option_of`). In a group, the row extractor is asked only
for the fields without options, the ones a report states, and `code_rows` then gives
each row one option per coded field in a second call that sees the report and the
rows. Finding a number and saying which category it falls in are two tasks. A coded
cell is `{value, coded: true}`: a choice, checked against the list, with no quote to
verify. An answer that is not an option is not kept and is named in the conflicts.
A field takes one option; a field that takes several is not supported yet.

## One group at a time

`targeted.py` asks a report one question: the numbers for one analysis group a
reviewer names -- its outcome, what that means, its subgroup or time point, the
comparison and the data type -- or that the report does not give them. It is the
question an extraction benchmark asks, and MedSR-Copilot's systems answer. The relational extractor answers
another: everything the report gives, each outcome under the report's own name,
which result a meta-analysis takes being the synthesis's decision. The answer is
in the relational form, with the relational prompt's rules for numbers,
denominators and quotes, so `ExtractionTool` checks and re-asks its quotes as for
any extraction; the group reaches it as the action's `target`. It gives no flat
fields, and a review calls it only through `by_group.py`, below. What it is told is
`extraction_targeted.prompt.yaml`.

`by_group.py` makes it a review's extraction (`screening_policy.extraction_form:
targeted`). Each included report is asked for every analysis group the synthesis
strategy declares (`domain/declared_outcomes.asked_groups`): each declared outcome,
with its `data_type`, under each `comparison` category, or only the pairs listed
under `analyses`. Which report belongs in which group is not said; finding that is
the extraction. The answers are kept as one relational extraction, each answer's
ids prefixed by its group, and each outcome carries `asked_outcome` and
`asked_comparison`, which the synthesis places it under without harmonising its
wording. An empty answer is listed under `groups_asked` and is not a conflict.
`KHERAD_EXTRACTION_PARALLEL_GROUPS` asks several groups of one report at once.

## Proposing the form

`form.py` asks a model for the extraction form itself, from the review's title, question
and criteria: the fields, which of them repeat together as rows, which are chosen from
options, and what each means, in the terms of the review's own field of study. It is
told to take nothing from another discipline by habit. `checked_form` keeps what the
protocol can hold and drops the rest without failing the proposal. Nothing here changes
state: the proposal is a draft on the protocol page, recorded as proposed, and becomes
the review's form only when a reviewer saves it. What it is told is
`extraction_form.prompt.yaml`.

What the four extractors are told is here, one file each with its own version:
`extraction.prompt.yaml`, `extraction_relational.prompt.yaml`,
`extraction_rows.prompt.yaml` and `extraction_coding.prompt.yaml`; `evaluator.py` assembles them.
The targeted extractor's own pieces are `extraction_targeted.prompt.yaml`, assembled in `targeted.py`. The relational schema is a piece of the second:
change it together with `relational.py`, which reads what it asks for.
