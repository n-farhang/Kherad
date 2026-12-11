# Contributing to Kherad

Thank you for helping. Kherad runs systematic reviews whose results people rely
on, so most of what follows is about keeping a change honest: checked, in the
right place, and recorded.

Security problems go through [SECURITY.md](SECURITY.md), not an issue.

## Setting up

```bash
uv sync --extra dev
```

`uv sync` creates `.venv` with Kherad installed in editable mode and the
development tools, at the versions in `uv.lock`. Node is needed for the UI tests (`node --test`); without it they
are skipped, and a green check has then not tested the UI.

## The check is the gate

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
.venv/bin/ruff check .
PYTHONPATH=src .venv/bin/mypy --strict --follow-imports=silent src/kherad/domain/state src/kherad/domain/contracts.py
```

The test suite, ruff and mypy. A red result means the change is not finished.
The number of tests never goes down.

To run part of the suite:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_layers.py
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -k test_ambiguous
```

(`python -m unittest tests.test_x` does not work here; use `discover`.)

Tests never touch the network. HTTP sessions, search adapters and model
clients are injected, and a test that needs one passes a fake.

## Where code goes

- **Five layers, one direction:** `interfaces → application → agents →
  infrastructure → domain`. A module imports from its own layer or a later one.
  `tests/architecture/test_layers.py` enforces it.
- **One folder per phase under `agents/`** (`search/`, `screening/`,
  `fulltext/`, …), split by role: `agent.py` decides what happens next,
  `tool.py` does it and returns an `Observation`, `evaluator.py` holds the
  model call and its prompt, `verification.py` checks quoted spans. A helper
  that is none of these gets its own module in that folder. The top level of
  `agents/` holds no modules.
- **A rule shared by several phases with no I/O belongs in `domain/`.**
- **Derivations are pure functions** under `domain/derivations/`: everything
  the UI shows is derived from state and the ledger, and nothing in the browser
  computes a review fact.
- **The UI is plain JavaScript in `ui/`**, outside the package, with no build
  step. `node scripts/ui_imports.mjs` checks its import rules. Use `askText` and
  `askConfirm` from `ui/js/components/dialog.js`, never `window.prompt` or
  `window.confirm`.

When you add a file, update its folder's `README.md` and the package's
`__init__.py` exports in the same change.

`TECHNICAL_ARCHITECTURE.md` explains the design.
Two ideas matter most. The PRISMA phase order is a state machine over persisted
flags, not a model. Every include or exclude decision is a person's, however
many agents agree.

## Conventions that catch people out

- **State changes only through tools**, as per-record deltas in
  `Observation.result["state_update"]`, never whole collections.
- **Read a decision through its derivation** (`final_decision`), never the raw
  field.
- **Counts that look alike are not the same thing:** database occurrences,
  unique records, reports and studies are four denominators; a retrieval
  failure is "not retrieved", not an exclusion.
- **A dimension's units are part of its value**: read it with
  `dimension_value`.
- **Functions have a length limit** (`tests/architecture/test_function_length.py`). An
  entry on its known-long list may only get shorter.
- **Golden fixtures** in `tests/golden/` record what the derivations and HTTP
  routes produced. Regenerate only the fixtures your change affected, never
  the snapshots of local reviews, and read the diff before committing it.

## Sending a change

- Keep a commit to one change and say *why* in its message, not only what.
- Stage the files you mean by name; avoid `git add -A`.
- Run `.venv/bin/ruff check . --fix` after moving or renaming a module, and
  read what it changed.
- Add a test that fails without your change. For a bug, show the bug first.
- Open a pull request against `main` describing what changed, why, and how you
  checked it.
