# PRISMA reporting

Builds the flow a paper reports, and reconciles it against the decisions
actually recorded. A stored counter that disagrees with the ledger is an
error, not a rounding difference.

`agent` decides when it can be written; `tool` writes it.

`narrative` writes the results section a paper reports -- study selection,
study characteristics, risk of bias in studies, results of syntheses and their
interpretation, in PRISMA 2020 order -- as a pure function of the review's
records, without a model. Every study is cited and linked to its paper, every
number is read from the record that holds it, and the PRISMA page offers it as
Markdown or plain text to copy.

The numbers and study characteristics of study selection, study characteristics
and each synthesis group are not read by the sentences themselves:
`domain/report_facts` states each as a fact with an identifier, the studies it
rests on and the place in the records it came from, and the narrative prints
the fact's text. A fact the analysis does not have is absent, so a sentence
asks the ledger rather than the record. So are the judgements of risk of bias
per instrument; the paragraph on how it was assessed still reads its counts
directly.
`facts` assembles one review's whole ledger from its state document
(`review_ledger`).

Where the review asks for it (`screening_policy.narrative_agents`), agents
write the paragraphs of the results whose numbers are all facts: study
selection, the overview of study characteristics, how the studies were judged
for risk of bias, and each synthesis group that was pooled or described across
several studies. One paragraph is one
step, and each step is write, review, revise:

| File | Holds |
| --- | --- |
| `agent.py` | what happens next: the report, then each writable paragraph not yet written from the facts it has now, then the reviewer's gate |
| `tool.py` | building the PRISMA report |
| `narrative.py` | the code's own wording of every section, and `report_paragraphs`: the writable paragraphs of a review |
| `paragraphs.py` | a `Paragraph` -- the facts the code's paragraph printed, the studies it cited, its wording, and a fingerprint of the three -- and `Paragraphs`, which puts the agents' text in a paragraph's place only where a stored one was accepted and was written from the same facts; and `writing_record`, what the page shows under such a paragraph: whose text stands (`agents`, `code`, `stale`, `unwritten`), why, and every draft as it reads with what was found in it, in words for a person |
| `writing.py` | `ReportWritingTool`: the writer drafts, the checks run, the reviewer reads a draft that passed them, the writer is shown everything found and writes again (twice at most); the agents' paragraph stands only if its last draft passes everything, else the code's does and the record says why. Every draft is kept |
| `evaluator.py` | the two model calls: `LLMReportWriter` (write, revise) and `LLMReportReviewer` (a verdict per sentence: supported, overstated, unsupported) |
| `report_writer.prompt.yaml`, `report_reviewer.prompt.yaml` | what each is told, one file each |
| `verification.py` | the mechanical checks on a draft: every handle names a fact or a study of the paragraph, no number is typed in digits or in words, every fact and study the code's paragraph states is there, and so is each of the code's words for a stage of selection, for being counted and for a statistic, a pooled estimate's name among them (`KEPT_TERMS`) that its paragraph uses |
| `facts.py` | one review's ledger |

A writer names a fact as `[[f1]]` and a study as `[[s1]]`; the number and the
citation a reader sees are put in by the code, so a number that is not in the
records cannot be printed. What the checks cannot see -- words that say more
than the facts -- is the reviewing model's to find, and the person approving
the report still reads it: a reviewer model that passes a sentence has not
made it true. The reviewer is another model than the writer wherever the
review names one for any role, and the record says when it was not.

How risk of bias was assessed (a methods statement, with each instrument's
citation), each study's own sentence, single-study results and the
interpretation are the code's wording only. An instrument's name is a `term`
of its paragraph: the one thing with a digit in it a writer types itself.

The automation disclosure names each environment the review ran under: the
package version and commit (and whether the tree had uncommitted changes),
Python and platform, every model setting a role used, and the switches that
change what agents do. The orchestrator records one immediately before a tool
runs under an environment the ledger has not named (`run_environment_recorded`),
never on an idle run, so each record is followed by the steps that ran under
it. The report counts only environments a step ran under, by ledger order, and
`missing_fields` says when steps predate the first record, when steps ran under
several environments, when the code had uncommitted changes or no commit, and
when a local model is named by a tag such as `:latest` that does not fix its
weights and the endpoint gave no digest. Every command the CLI runs sets
`KHERAD_RECORD_MODEL_DIGESTS=1`, and the environment then records each local
model's digest from Ollama's `/api/tags`, asked again at most once a minute,
so a model pulled while the workspace runs becomes a new environment. Other
local servers have no such listing; there the gap stays and the digest is
yours to state.
