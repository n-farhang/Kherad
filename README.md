<p align="center">
  <img src="https://raw.githubusercontent.com/n-farhang/Kherad/main/ui/kherad.gif" alt="Kherad logo" width="180">
</p>

# Kherad: An Evidence-Grounded Agentic Framework for Human-in-the-Loop Systematic Reviews

https://github.com/user-attachments/assets/46ea64fa-ea57-43b7-95b6-f5fabf3cfde9

Kherad is an open-source, locally deployable agentic framework for systematic
reviews, from literature search to meta-analysis and PRISMA 2020 reporting. It
supports both proprietary and local language models, lets researchers place
human-in-the-loop approval gates at any stage, and grounds every decision in
source quotations that are verified in code.

## How it works

- **A deterministic pipeline with specialized agents.** The order of the review
  stages is fixed in code. Screening, data extraction and risk-of-bias
  assessment are delegated to agents.
- **Decisions grounded in verified quotations.** Every judgment comes with a
  quotation, and a verifier checks that the quotation appears in the source
  document. Fixed rules then compute eligibility decisions, bias ratings and
  pooled estimates from the verified judgments. An unverified quotation cannot
  support an exclusion or a favourable bias rating.
- **Three independent assessors.** At title-and-abstract screening and at
  full-text eligibility, three isolated assessors judge every criterion of the
  protocol. When they disagree, an optional deliberation round lets them
  revise. In the fully automated mode the decision is the majority of the three
  after deliberation; in the human-in-the-loop mode their outputs support the
  reviewer, who decides.
- **Configurable human-in-the-loop gates.** The protocol says at which stages a
  reviewer must approve. A review runs with a person at every gate, at some, or
  fully automated.
- **An auditable record.** Every step is written to an append-only provenance
  ledger with the model, the prompt version and the verified quotations. The
  PRISMA 2020 flow diagram and the results section are assembled from the
  recorded decisions.
- **Model-agnostic and local.** Kherad runs with a local open-weight model
  (Ollama, vLLM, LM Studio), so documents never leave the machine, or with a
  hosted provider.

| Stage | What Kherad does |
| --- | --- |
| Protocol and retrieval | A protocol defines the question, eligibility criteria, verbatim database queries (up to 12 sources), risk-of-bias instrument, extraction schema, synthesis settings, model roles and approval gates. Records come from database queries, bibliographic imports, identifier lookups, PDF uploads and citation tracking. |
| Screening and eligibility | Three assessors per record and criterion, quotations verified, optional deliberation, decision by rule or by the reviewer. |
| Data extraction | A schema set by the researcher or proposed by an agent; every non-categorical value needs units and a verified quotation that contains it. |
| Risk of bias | RoB 2 (with cluster and crossover variants), RoB 1.0, QUADAS-2, and domain adaptations of ROBINS-I, ROBIS and PROBAST/PROBAST+AI. RoB 2 and QUADAS-2 ratings are computed from the signalling answers by the tools' published algorithms. |
| Synthesis | Analysis groups rebuilt by rule from outcome, metric, units and time point; descriptive summaries for every group; meta-analysis only when the protocol allows it (random-effects REML with Hartung–Knapp intervals by default; fixed-effect, DerSimonian–Laird and Paule–Mandel also available). |
| Reporting | A PRISMA 2020 results section and flow diagram, with exportable protocol, synthesis, risk-of-bias and automation-disclosure records. |

## Results reported in the paper

Kherad was evaluated on seven benchmarks in the fully automated mode, with one
local 30B open-weight model and no task-specific training.

| Task | Benchmark | Kherad | Comparison |
| --- | --- | --- | --- |
| Full-text study selection (two stages) | AgentSLR: Lassa, Marburg, Nipah, SARS | macro F1 0.79–0.88 | above every published AgentSLR baseline on all four |
| Data-type flagging | AgentSLR: Lassa, SARS | F1 0.71–0.93 on Lassa, 0.62–0.81 on SARS | among the top AgentSLR systems |
| Numerical data extraction | MedSR-Bench, Yun Bench | 54.8% and 61.4% item accuracy | comparable to MedSR-Copilot (63.5%, 63.4%) |
| Risk of bias, RoB 1.0 | MedSR-Bench test set | 67.3% accuracy | MedSR-Copilot, trained for the task: 70.1% |
| Risk of bias, RoB 1.0 | RoBBR test set | 58.4% accuracy | MedSR-Copilot: 64.3% |
| Risk of bias, RoB 2 | 27 MedSR-Bench trials | κw = 0.36 against Cochrane authors | |
| Meta-analysis, five reviews | MedSR-Bench | 83% of analysis groups rebuilt, 55% of conclusions reproduced (oracle trials); 80% and 44% with its own trial selection | |

The scripts that produced these numbers are under
[`scripts/evaluation/`](scripts/evaluation). The benchmark data and the stored
runs are not part of this repository.

> **Using an external model is your decision.** A hosted provider or a 9router
> model receives the protocol, titles, abstracts and full texts. Read
> [`docs/DISCLAIMER.md`](docs/DISCLAIMER.md) first. A local model keeps everything on
> this machine.

| Read next | |
| --- | --- |
| [`docs/TECHNICAL_ARCHITECTURE.md`](docs/TECHNICAL_ARCHITECTURE.md) | How it is built: modules, state, provenance, APIs |
| [`docs/models.md`](docs/models.md) | Models, keys and recommended setups |
| [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) | Where code goes and how a change is checked |

## Install and run

There are two ways to install it. Both end at the same page in a browser.

| | Route A: on this machine | Route B: Docker |
| --- | --- | --- |
| You install | [uv](https://docs.astral.sh/uv/) (it fetches Python 3.12 itself) | Docker Desktop, or Docker Engine with the compose plugin |
| Works on | Linux, macOS; Windows through WSL, or [without the script](#windows-without-wsl) | Linux, macOS, Windows |
| Start | `./run-workspace.sh` | `docker compose up -d --build` |
| Go to | the steps below | [Docker](#docker) |

Neither route installs a model. Without one the workspace still opens and the
agents run on labelled placeholders, which is enough to look around and not
enough to complete a review; [Models](#models) adds one, and both routes say
at every start whether the model you configured can be reached.

### Route A, step by step

**1. Prerequisites.** `git`, and uv:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal afterwards so `uv` is on the `PATH`. Python 3.12 or newer
is needed, and `uv sync` downloads it if the machine has none. Node.js is
needed only for the UI tests and for 9router.

**2. Get the code and install it.**

```bash
git clone https://github.com/n-farhang/Kherad.git
cd Kherad
uv sync --extra dev
```

`uv sync` creates `.venv` with everything pinned. It installs exactly the
extras named and removes the rest, so add `--extra paddle` (or `--extra ocr`)
every time if you read scanned PDFs (`KHERAD_OCR`).

**3. Settings (optional now, needed for a model).**

```bash
cp .env.example .env && chmod 600 .env
```

As copied, it names `llama3` on an Ollama on this machine: the two lines under
*MINIMUM* are all a working start needs, and `ollama pull llama3` supplies the
model. Everything else in the file is optional; [Models](#models) covers
stronger models and hosted providers.

**4. Create a review.** A review is defined by a protocol file:

```bash
cp examples/research_config.json my_review.json
.venv/bin/kherad init --config my_review.json --data-dir data/reviews
```

It prints `created review my-ai-health-review` (the `review_id` in the file).
`examples/readmission_ml_review.json` (machine-learning prediction of hospital
readmission) is the default review, a complete protocol if you would rather
start from one, and `examples/templates/demo-readmission-protocol.json` is the
same protocol saved for *Start from a saved protocol* in the workspace.

**5. Start the workspace.**

```bash
./run-workspace.sh
```

When it works it prints this, and hands the terminal back:

```text
review    : my-ai-health-review
reviewer  : local-reviewer
9router   : not configured (no NINEROUTER_API_KEY)
ok        : qwen3:32b is installed on the model server at http://127.0.0.1:11434
workspace : running on :8080 (pid 12345)
evaluators: qwen3:32b

open      : http://127.0.0.1:8080/?t=…
log       : logs/workspace.log
```

Open the `open` link in a browser on the same machine; the `t=` value is the
access token, so the link is the login. A line that starts with `fix` instead
of `ok` names something missing and the command that supplies it (see
[Troubleshooting](#troubleshooting)); the workspace starts either way.

**6. Stop it.** It runs in the background; Ctrl-C and closing the terminal do
not stop it. The script prints the command for your machine:

```bash
fuser -k 8080/tcp                                # Linux
lsof -ti tcp:8080 -sTCP:LISTEN | xargs kill      # macOS
kill $(cat logs/workspace-8080.pid)              # anywhere: the process id the script recorded
```

Stopping is safe at any point: state is committed per action and the review
resumes where it left off.

### Windows without WSL

`run-workspace.sh` is a bash script, so on Windows the
simple routes are Docker (below) or WSL, where Route A applies unchanged. The
program itself is plain Python and also runs directly, in PowerShell; you then
start the server yourself, in the foreground:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # uv; then open a new terminal
git clone https://github.com/n-farhang/Kherad.git
cd Kherad
uv sync --extra dev
copy .env.example .env
copy examples\research_config.json my_review.json
.venv\Scripts\kherad init --config my_review.json --data-dir data\reviews
.venv\Scripts\kherad doctor
.venv\Scripts\kherad serve my-ai-health-review --data-dir data\reviews
```

`serve` prints the link and keeps the terminal; Ctrl-C stops it. A new token is
generated at each start unless `KHERAD_TOKEN` is set in `.env`. 9router is not
started for you here: run it in a second terminal if you use it.

**Afterwards.**

```bash
.venv/bin/kherad doctor                 # can the configured models be reached? what is missing?
.venv/bin/kherad user add ada           # optional: reviewers log in by name instead of the link
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests   # the test suite
```

## Ways to run it

| Need | Command |
| --- | --- |
| Every review, in the background, with a stable link | `./run-workspace.sh [review-id]` |
| One review, in the foreground, a fresh token each start | `.venv/bin/kherad serve <review-id> --data-dir data/reviews` |
| The review advances by itself while you decide in the browser | `.venv/bin/kherad live <review-id> --data-dir data/reviews` (beside `serve`, whose page then shows *kherad live working*; Ctrl-C stops after the step in progress, a second Ctrl-C stops at once) |
| One unattended step to the next decision, for cron | `.venv/bin/kherad auto --config my_review.json --data-dir data/reviews` |
| One phase at a time | set the mode to *step by step* under **Protocol → Run settings** |
| No person at all | mode *automated*; every decision is then labelled as automated |
| In a container | `docker compose up -d --build`, see [Docker](#docker) |
| Check the models before starting | `.venv/bin/kherad doctor` |
| The offline demo, no model needed | `.venv/bin/python examples/research_demo_review.py --stop-at screening --serve` |

**From a script.** Everything the browser does goes through the JSON API, and
the access token works as a bearer header (`TOKEN` is the `t=` value in the
printed link, or `KHERAD_TOKEN` if you pinned one):

```bash
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8080/api/reviews
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8080/api/r/<review-id>/prisma
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8080/api/r/<review-id>/protocol/export > protocol.json
curl -s -X POST -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  http://127.0.0.1:8080/api/r/<review-id>/new-search \
  -d '{"kind": "manual", "identifiers": ["10.1136/bmj.n71"], "method": "citation_chasing", "note": "found in a reference list"}'
```

The routes are listed in [`docs/TECHNICAL_ARCHITECTURE.md`](docs/TECHNICAL_ARCHITECTURE.md#9-http-api-and-ui).

**Beyond this machine.** The workspace binds `127.0.0.1` and refuses any other
address without TLS, because the token is the whole authorisation. Make a
certificate and serve over HTTPS, or put a TLS proxy in front and pass
`--insecure-allow-remote`:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -keyout key.pem -out cert.pem \
  -subj "/CN=your-host" -addext "subjectAltName=DNS:your-host"
.venv/bin/kherad serve <review-id> --data-dir data/reviews --host 0.0.0.0 --tls-cert cert.pem --tls-key key.pem
```

Add accounts (`kherad user add`) before anyone else connects, so each reviewer
decides under their own name.

## Models

Each model-backed role of a review (three screeners, three full-text
assessors, extraction, risk of bias, synthesis, search strategist) names its
own model under **Protocol → Run settings**. The name says where it runs:

| Written as | Runs on | Set in `.env` |
| --- | --- | --- |
| `qwen3:32b` (bare name) | your local server: Ollama, vLLM, LM Studio | `KHERAD_LLM_BASE_URL`, `KHERAD_LLM_MODEL` |
| `9router:<model>` | a 9router gateway on this machine | `NINEROUTER_API_KEY` |
| `openai:…`, `anthropic:…`, `google:…`, `openrouter:…` | that provider | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` |

Restart the workspace after editing `.env`. Screening agreement counts as
independent only between three different models.

**Ollama (local).** Three things have to be true, and `kherad doctor` checks
all three: Ollama is installed, it is running, and it has the model.

1. Install it from [ollama.com](https://ollama.com) (`ollama --version` says
   whether it already is).
2. Pull a model. `qwen3:32b` needs about 20 GB of disk and as much memory;
   pick a smaller one on a laptop, and `ollama list` shows what you have:

   ```bash
   ollama pull qwen3:32b
   ```

3. Run the server. The desktop app (macOS, Windows) and the Linux service run
   it already; by hand it is:

   ```bash
   OLLAMA_NUM_PARALLEL=3 OLLAMA_CONTEXT_LENGTH=65536 ollama serve
   ```

   The two variables let the three assessors of a record run at once with a
   fixed context each (for the systemd service, put them in `sudo systemctl
   edit ollama`). `address already in use` here means it is running already.
   To screen several records at once, set `KHERAD_SCREENING_PARALLEL_RECORDS`
   in `.env` and give Ollama three slots per record (3 records need
   `OLLAMA_NUM_PARALLEL=9`). After a reboot check that `ollama ps` says
   `100% GPU`; if it says CPU, run `sudo systemctl restart ollama` (the
   workspace also warns on the review's overview when a model is off the GPU).
   While the workspace runs, Ollama's own log is copied to `logs/ollama.log`:
   which model loaded, on which device, and how long each request took. On
   Linux that needs, once, `sudo usermod -aG systemd-journal $USER` and a new
   login; `./run-workspace.sh` says so when it cannot read it.
4. Name it in `.env`, with the model exactly as `ollama list` prints it:

   ```bash
   KHERAD_LLM_BASE_URL=http://127.0.0.1:11434/v1
   KHERAD_LLM_MODEL=qwen3:32b
   ```

5. Check, then restart the workspace:

   ```bash
   .venv/bin/kherad doctor
   ```

**9router (gateway to many providers, including free models).** Needs Node.js:

```bash
npm install -g 9router
```

Put the API key from 9router's dashboard in `.env` as `NINEROUTER_API_KEY`;
`./run-workspace.sh` then starts 9router on `127.0.0.1:20128` beside the
workspace and stops it with it (`NINEROUTER_AUTOSTART=0` leaves it alone; its
log is `logs/9router.log`). Connect provider accounts in its dashboard at
http://127.0.0.1:20128. In a review, name a model `9router:<model>`; the menu
offers the models matching `NINEROUTER_MODELS` (default `*free*`). Free models
return empty answers when their upstream is overloaded, and 9router forwards
the papers to whoever serves the model.

## Docker

The workspace runs as one container. The model stays outside it: an Ollama on
this machine, or a hosted provider. Reviews are kept in `./data` on the host
and `.env` is read if present.

**Prerequisites.** Docker Desktop (macOS, Windows) or Docker Engine with the
compose plugin (Linux), and it has to be running: `docker info` prints server
details when it is, and `Cannot connect to the Docker daemon` when it is not
(open Docker Desktop, or `sudo systemctl start docker`).

**1. Start it.**

```bash
git clone https://github.com/n-farhang/Kherad.git
cd Kherad
cp .env.example .env                                     # optional: model and keys
KHERAD_UID=$(id -u) KHERAD_GID=$(id -g) docker compose up -d --build
docker compose ps                                         # STATUS should reach "Up ... (healthy)"
docker compose logs workspace                             # the model check, and the link
```

On Windows PowerShell leave out the two `KHERAD_` variables.

**2. Read the log.** When it works it ends like this:

```text
review    : readmission-ml-demo
model     : qwen3:32b at http://host.docker.internal:11434/v1
ok        : qwen3:32b is installed on the model server at http://host.docker.internal:11434
KHERAD review workspace: http://127.0.0.1:8080/?t=aPDgYqV7CyzOpDk9QdQW...
```

A `fix` line in place of `ok` says what the model needs and the command for
it; the workspace runs either way.

**3. Open that link in a browser on the same machine.** There is no username
or password yet: the `t=` value is the access token, generated at start, and
the link is the login. Anyone holding it can record decisions as `reviewer`,
so do not share it. The first start creates a review from
`examples/readmission_ml_review.json`, so the page opens on a
review already.

**4. Give each reviewer a login (optional).** Once one account exists the
token link no longer opens the page; the workspace shows `/login` instead and
each person signs in under their own name:

```bash
docker compose exec workspace kherad user add ada --name "Ada Lovelace"   # asks for a password (6+ characters)
docker compose exec workspace kherad user list
```

Accounts live in `./data/reviews/accounts.json` on the host, so they survive
`down` and `up`. (The token still works for scripts as a bearer header.)

**5. Stop and start again.** Reviews, accounts and settings stay under `./data`:

```bash
docker compose down
KHERAD_UID=$(id -u) KHERAD_GID=$(id -g) docker compose up -d   # a new token is printed unless KHERAD_TOKEN is set in .env
```

After editing `.env`, run `up -d` again; after `git pull`, add `--build`.

**The model, from inside a container.** `127.0.0.1` in a container is the
container, so the entrypoint rewrites a `127.0.0.1` or `localhost` model
address from `.env` to `host.docker.internal`, the host, and says so in the
log. The same `.env` therefore serves both routes.

- *macOS and Windows (Docker Desktop):* that reaches the Ollama app as it is.
- *Linux:* Ollama listens on `127.0.0.1` only by default, which a container
  cannot reach. Either share the host's network, which also needs port 8080
  free on the host:

  ```bash
  KHERAD_UID=$(id -u) KHERAD_GID=$(id -g) docker compose -f compose.yaml -f compose.host.yaml up -d --build
  ```

  or let Ollama listen on every interface (`OLLAMA_HOST=0.0.0.0`, in `sudo
  systemctl edit ollama`) and keep the plain command.
- *Ollama in a container too* (a machine with the NVIDIA Container Toolkit):
  set `KHERAD_LLM_BASE_URL=http://ollama:11434/v1` in `.env`, then
  `docker compose --profile ollama up -d` and
  `docker compose exec ollama ollama pull qwen3:32b`.
- *9router* runs on the host, not in the container: start it there
  (`9router --host 127.0.0.1 --port 20128 --no-browser`); on Linux it needs
  the host-network form above.

**Settings.** `KHERAD_UID`/`KHERAD_GID` make the container run as you, so the
files it writes are yours; put both in `.env` to stop typing them. Every
review under `./data` is served; the link opens the one last worked on, or
`KHERAD_REVIEW`. `KHERAD_PORT` moves the workspace off 8080; `KHERAD_TOKEN`
keeps the same link across restarts. The port is published on `127.0.0.1`
only, so nothing outside this machine can reach it. Without compose, the
`docker run` form and what each flag is for are at the top of the
[`Dockerfile`](Dockerfile).

## Troubleshooting

Start with what the workspace itself says: `./run-workspace.sh` and
`docker compose logs workspace` print a `fix` line for each thing a model
needs, `.venv/bin/kherad doctor` prints them again at any time (for the
container, `docker compose restart workspace` and read the log again), and
everything the server reports goes to `logs/workspace.log`.

| What you see | Why | What to do |
| --- | --- | --- |
| `no virtualenv at ./.venv/bin/python` | nothing is installed yet | `uv sync --extra dev` |
| `uv: command not found` | uv is not installed, or the terminal predates it | install it (Route A, step 1) and open a new terminal |
| `no reviews under data/reviews yet` | a review has to exist before it can be served | `.venv/bin/kherad init --config my_review.json --data-dir data/reviews` |
| `port 8080 is already in use` | a workspace is already running, here or in Docker | open the link it prints, stop it (the message has the command; `docker compose down` for the container), or `PORT=8090 ./run-workspace.sh` |
| `Bind for 127.0.0.1:8080 failed: port is already allocated` | the same, seen by Docker | stop the other workspace, or `KHERAD_PORT=8090 docker compose up -d` |
| `workspace : failed to start` | the server exited; the lines under it are its own words | the last of them is the reason; a `ConfigError` names the `.env` variable to fix |
| `fix: no model is configured` | `.env` names no model and no provider key | [Models](#models); placeholders run until then |
| `fix: the local model server is not answering` | Ollama is not installed or not running | install it, then `ollama serve` or open the app; on Linux with Docker, see *The model, from inside a container* |
| `fix: … is up but does not have <model>` | the model was never pulled, or `.env` spells it differently | `ollama pull <model>`, or copy the name from `ollama list` |
| `fix: NINEROUTER_API_KEY is set but 9router … is not answering` | 9router is not installed or not started | `npm install -g 9router` (needs Node.js); `./run-workspace.sh` then starts it |
| `Cannot connect to the Docker daemon` | Docker is installed but not running | open Docker Desktop, or `sudo systemctl start docker` |
| `docker: 'compose' is not a docker command` | the compose plugin is missing | install Docker Desktop, or the `docker-compose-plugin` package |
| container is `Up (healthy)` but the browser gets no answer | an older checkout, whose compose file shared the host's network: Docker Desktop has none | `git pull`, then `docker compose up -d --build`; and do not use `compose.host.yaml` on macOS or Windows |
| container keeps restarting | it exits at start; the log says why | `docker compose logs workspace` |
| `cannot write to /data/reviews` | `./data` belongs to another user | start with `KHERAD_UID=$(id -u) KHERAD_GID=$(id -g)`, or `sudo chown -R $(id -u):$(id -g) data` |
| the link answers `401` | the token is from an earlier start | take the link from the newest log lines, or pin `KHERAD_TOKEN` in `.env` |
| the link shows a login page | accounts exist, so the link is no longer the login | sign in, or `kherad user list` to see who can |
| a model is greyed out in **Run settings** | its key is missing or its server is down | `kherad doctor` says which |
| an action in the page does nothing | the server refused it and said why | read the end of `logs/workspace.log` |
| **The local model is not on the GPU** on the overview, or a run crawls | Ollama started before the GPU driver, usually after a reboot | `sudo systemctl restart ollama`, then `ollama ps` should say `100% GPU`; `logs/ollama.log` shows what it found |
| `ollama log: not readable by …` | the journal of another service needs the `systemd-journal` group | `sudo usermod -aG systemd-journal $USER`, log in again, restart the workspace |

