# Search

Runs the protocol's query against each database, records every search as an
append-only batch, and folds what comes back into the review's records. A
search repeated next year is a new batch, not a rewrite of the old one.

`agent` plans and replans, `tool` executes, `repository` stores, `adapters`
talk to each database, `importers` read an export file. `citations` walks
OpenAlex's citation graph from a known study, backward to its references and
forward to the papers citing it; every record it returns is a citation-searching
occurrence, never a database one.

`strategist` is the search agent's one-shot judgement -- revise one query, or
conclude -- and `diagnostics` is what it is shown. What it is told, and how the
search's progress is worded for it, is in `search_strategy.prompt.yaml`.
