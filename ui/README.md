# The review workspace

Plain HTML, CSS and ES modules; no bundler, no build step. Everything shown
comes from `/api/*`, which the server derives from the persisted review state
and its ledger — nothing here computes a review fact.

The UI is a separate deliverable from the `kherad` package. The server
(`kherad.interfaces.http`) serves it from an explicit `ui_dir`, from
`KHERAD_UI_DIR`, from this directory when run from a checkout, or from the
copy a wheel carries as `kherad/ui` (`setup.py` puts it there at build time);
nothing in the package imports it.

## Modules

```
js/
  main.js        the entry: registers the runtime's hooks, wires the DOM, routes
  state.js       the app object and the label tables — the only shared state
  api.js         scoped(), api(), post(), signedOut()
  dom.js         $, esc, n, fmtTs, label, toast, pill, badge, jbadge, actorSymbol, actorTag, runStatePill
  theme.js       the light/dark toggle
  disclosure.js  which <details> are open and where lists are scrolled, kept across a rerender
  polling.js     when a background poll must hold, and how often to poll
  runtime.js     isEditing, refresh, schedule; hooks; rerender(), navigate()
  shell.js       the chrome: header, stage rail, nav, sign-out, run
  router.js      route(), renderView(), the hash grammar
  components/    what more than one page renders:
                 cards, panels, tabs, tables, events, warnings, dialog (askText, askConfirm),
                 search (the query editor), sources (the source table), bulk_fulltext (uploads),
                 document_details, criterion_settings, model_picker (the models per role),
                 prisma_diagram (the PRISMA 2020 flow as SVG) and figure_export (its downloads),
                 protocol_template (saving a protocol to a file, loading one),
                 synthesis_view, synthesis_outcomes, meta_analysis_settings (whether and how it pools), narrative,
                 timing (a phase's time spent and forecast, as the server derived them)
  pages/         one module per view: projects, protocol, stage (the dispatcher), overview,
                 screening, stages, records, record, synthesis, prisma, activity
```

Four rules keep this from being the old 2,237-line closure in eighteen
files, and `scripts/ui_imports.mjs` enforces them when it regenerates the
import headers:

- nothing imports `main.js`;
- the runtime decides *when* to render and reaches the router and the shell
  only through the hooks `main.js` registers, so no module below the entry
  imports one above it;
- a page never imports the router — it calls `rerender()` or `navigate()`.
- pages import components, never each other — except `pages/stage.js`, which
  dispatches to the stage pages; components import only `api`, `dom`,
  `runtime` and `state`.

## Colour, state and who acted

`styles.css` opens with the palette: one set of token names with a light and a
dark value each. A rule names a token, never a colour, so both themes change
together; `tests/js/palette.test.mjs` computes the contrast of every pair that
is drawn (4.5:1 for text, 3:1 for a control's outline) in both themes and
fails on a colour written into a rule. The login, password and reset pages are
served before there is a session to load a stylesheet with, so they restate
the values they use, and the same test holds them equal. A rule that no
module or page names is dead and is removed, not kept for later.

Nothing is said by colour alone:

- a **button** has five states -- rest, hover, focus, pressed, disabled -- and
  a kind (`btn-primary`, `btn-human`, `btn-danger`, `btn-ghost`) only names
  the colours those states use;
- every **tab** bar is `.tabs-row` / `.tab`, and the open tab is `.is-active`
  with `aria-selected`: a thick bar, a fill and heavier type;
- a **status** pill or rail dot carries a symbol for its status as well as its
  colour;
- **who acted** is a symbol and a word: `actorTag("agent", "Agent 1")` and
  `actorSymbol("human")` from `dom.js`. A person is gold, the agents teal, and
  a gold button is a person's decision.

After moving a function between modules, run `node scripts/ui_imports.mjs`.
`tests/interfaces/test_ui_modules.py` checks every module parses and every import
resolves; `tests/js/` holds the unit tests, run from the same gate.
