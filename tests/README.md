# tests

The suite is `unittest`, run from the repository root:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests                     # all of it
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_layers.py   # one file, wherever it is
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -k test_ambiguous   # one test
```

No test touches the network: adapters, HTTP sessions and model clients are
injected.

## Layout

A test lives in the folder of the outermost layer it drives, in the order the
package's layers have (`interfaces → application → agents → infrastructure →
domain`). A test that builds a `ReviewService` is an application test even when
what it asserts is a derived count.

| Folder | Holds |
| --- | --- |
| `domain/` | The domain on its own: contracts, state, derivations, evidence statistics |
| `infrastructure/` | Document reading, OCR and the model client's plumbing |
| `agents/` | One phase's agent, tool or evaluator at a time, with the model stubbed |
| `application/` | A review driven through the service and the orchestrator: gates, runs, reviewer decisions |
| `interfaces/` | The HTTP server, the command line, and the runner of the UI's tests |
| `architecture/` | Rules about the repository as a whole: layer direction, function length, configuration, prompt files, the golden fixtures |
| `evaluation/` | The scripts under `scripts/evaluation/` |
| `js/` | The UI's module tests (`node --test`), run by `interfaces/test_ui_modules.py` |
| `golden/` | Recorded outputs for the offline demo review and every prompt sent; `make_fixtures.py` rebuilds them |
| `support/` | Builders and loaders that more than one test module uses. No tests |

## Conventions

- One file per behaviour, named for it: `test_<behaviour>.py`. Test classes are
  named for the situation and methods for what must hold.
- A test module never imports another test module. What two modules need goes
  in `support/`, imported as `from tests.support.<module> import ...`.
- A new folder needs an `__init__.py`, or discovery does not enter it.
- The test count never falls, and `tests/architecture/test_function_length.py`
  holds a limit that an entry may only move down.
