# Choosing models for a review

Every model-backed role in a review runs on the model its slot names, and any
slot can use any provider. You set them under **Protocol > Run settings >
Models**. They are run settings, so they stay editable after the criteria are
approved.

| Slot (policy key) | Role | If left unset |
| --- | --- | --- |
| `default_model` | the review's model | this workspace's model (`KHERAD_LLM_MODEL`) |
| `models` (three) | title/abstract screeners: eligibility, methodology and relevance focus | the review default |
| `eligibility_models` (three) | full-text eligibility, same three focuses | the screening models |
| `extraction_model` | data extraction, and reading a paper's own DOI, title and abstract | the review default, else screener 1 |
| `risk_bias_model` | risk-of-bias assessment | the same |
| `synthesis_model` | deciding which outcome descriptions name the same thing | the same |
| `search_model` | the search strategist that revises queries | the same |
| `planner_model` | the supervisory planner | the deployment's planner (`KHERAD_PLANNER_MODEL`), else none |

A slot holds a **model reference**, and how it is written says where it runs:

| Written as | Runs on |
| --- | --- |
| `muse-glimmer-spec:latest` (a bare name) | this workspace's own OpenAI-compatible endpoint (Ollama, vLLM or LM Studio) |
| `9router:oc/muse-spark-1.3-contributor-free` | a 9router gateway on this machine |
| `openai:gpt-5.5`, `anthropic:claude-opus-5`, `google:gemini-3.8-flash`, `openrouter:deepseek/deepseek-r1` | that hosted provider |

Only the text before the first colon is checked against the provider names,
so an Ollama tag such as `qwen3:32b` stays a bare name, which is also how every
review saved before providers existed still reads. A review stores references
only, never keys. Each assessment's provenance records the full reference, and
the `served_model` field shows any case where an endpoint answered with a
different model than the one requested.

## Keys

Keys go in `.env` and are never stored in a review. Restart the workspace after
adding one: `.env` is read when it starts.

| Provider | Variable | API used |
| --- | --- | --- |
| This workspace | `KHERAD_LLM_BASE_URL`, and `KHERAD_LLM_API_KEY` only if the server wants one | chat completions |
| OpenAI | `OPENAI_API_KEY` | chat completions, `https://api.openai.com/v1` |
| Anthropic | `ANTHROPIC_API_KEY` | Messages API (`anthropic` SDK) |
| Google Gemini | `GEMINI_API_KEY` | Gemini's OpenAI-compatible endpoint |
| OpenRouter | `OPENROUTER_API_KEY` | chat completions |
| 9router (gateway on this machine) | `NINEROUTER_API_KEY`, optionally `NINEROUTER_BASE_URL` (default `http://localhost:20128/v1`) and `NINEROUTER_MODELS` | chat completions |

## Which models can be called right now

**Hosted providers** are available when their key is set. If a provider has no
key, its models appear in the drop-downs but are disabled, and the list says
which variable to set. The server refuses to save a newly chosen model whose
provider has no key. If a key is removed later, the next call fails with the
same message and nothing is retried.

**The local endpoint and 9router** are servers this deployment runs itself, so
they can be down. Both can be used in one review. Each time the model menu
loads, the workspace asks each of them for its `/models`:

| The server | Means | What happens |
| --- | --- | --- |
| answers with its list | up | its models are offered; a local model it does not list is marked *not installed*, and a 9router model it does not list is not offered |
| refuses the connection or times out | down | shown as *not running at* its address; its models are disabled, and saving a newly chosen model on it is refused |
| answers something unexpected | unknown | nothing is turned off: it may still serve the model |

A call that finds nothing listening stops the phase with that reason, without
retries, and records no decision. A timeout is a slow model and is retried. A
model the server does not have (404) also stops the phase, with the server's
own reason. Start the server, or fix the model, and reload the page.

### 9router

9router reports its whole catalogue, and most of it answers "No active
credentials" until that provider's account is connected in 9router's
dashboard. The menu therefore offers only the models `NINEROUTER_MODELS`
matches: comma-separated patterns such as `oc/*,*qwen*`, `*` for all, and the
free models (`*free*`) when unset.

`./run-workspace.sh` starts 9router when `NINEROUTER_API_KEY` is set and nothing
listens on its port, bound to `127.0.0.1` and without opening a browser, and
stops it with the workspace. A 9router that was already running is left alone.
`NINEROUTER_CMD` replaces the start command, `NINEROUTER_AUTOSTART=0` turns
this off, and its output goes to `logs/9router.log`.

9router runs on this machine but forwards each request to a provider elsewhere,
so the text of the papers leaves the machine as it does with a hosted provider.
A free model can be changed or withdrawn upstream without notice.

## How reasoning models are called

A hosted reasoning model gets an output budget of at least 16,000 tokens and a
timeout of at least 300 s, because its thinking counts against the same budget
as its answer. Each provider is called its own way:

- **OpenAI.** The budget is sent as `max_completion_tokens` and no
  temperature is sent, because the reasoning models reject it.
- **Anthropic.** Thinking is adaptive (`thinking: {type: "adaptive"}`) and no
  temperature is sent. Claude Haiku 4.5 does not think, so it keeps the
  protocol's temperature.
- **Server-side model fallback is deliberately left off for Claude.** A refused
  request is reported as a refusal. Letting the API re-run it on another model
  would record one model's name on another model's judgement.
- **A refusal is never retried.** The classifier is not consistent, so asking
  again can get through. At screening and at full text, one assessor's refusal
  leaves the record or report to a reviewer, with the reason, and the phase goes
  on. In the phases after full text, the phase stops and says why.
- **Gemini, OpenRouter and 9router** use the same request as the local
  endpoint. A 9router model is not assumed to reason: it gets at least 4,000
  tokens and 90 s, or the deployment's own `KHERAD_LLM_MAX_OUTPUT_TOKENS` and
  `KHERAD_LLM_TIMEOUT` where those are larger, as hosted models also do.

## What is on offer (September 2026)

This list is a starting point, not a limit: **Other model…** accepts any model
a provider serves. Provider catalogues change faster than this file, so check a
provider's own model list before relying on an ID.

| Provider | Model | Reasoning | Context | Price in / out per M tokens | Good for |
| --- | --- | --- | --- | --- | --- |
| Local | `muse-glimmer-spec:latest` (Meta Muse Glimmer 30B) | yes | — | local GPU | the current setup |
| Local | `gpt-oss:120b` | yes | 128K | local GPU (~65 GB) | a strong open reasoning model |
| Local | `gpt-oss:20b` | yes | 128K | local GPU (16 GB) | small and fast |
| Local | `qwen3:32b` | hybrid thinking | 40K | local GPU | a second open family, for independent screeners |
| Local | `deepseek-r1:70b` | yes | 128K | local GPU | a third open family |
| OpenAI | `gpt-5.5` | yes | — | $5 / $30 | full text, extraction |
| OpenAI | `gpt-5.4` | yes | — | $2.50 / $15 | screening, everyday work |
| OpenAI | `gpt-5.4-mini` | yes | — | $0.75 / $4.50 | high-volume screening |
| Anthropic | `claude-opus-5` | yes | 1M | $5 / $25 | full text, extraction, risk of bias |
| Anthropic | `claude-opus-5-5` | yes | 1M | $4 / $20 | the newest Opus |
| Anthropic | `claude-sonnet-5` | yes | 1M | $2 / $10 | screening at volume |
| Anthropic | `claude-fable-5-1` | yes | 1M | $10 / $50 | the hardest judgements |
| Anthropic | `claude-haiku-4-5` | no | 200K | $1 / $5 | cheap, not recommended for eligibility |
| Anthropic | `claude-haiku-5-5` | yes | 1M | $0.10 / $0.50 up to a 100K prompt, $0.50 / $2.50 above | screening at volume |
| Google | `gemini-3.1-pro-preview` | yes | 1M | — | full text |
| Google | `gemini-3.8-flash` | yes | 1M | — | fast screening, long documents |
| OpenRouter | `deepseek/deepseek-r1` | yes | — | — | an open family without a GPU |
| OpenRouter | `qwen/qwen3-next-80b-a3b-thinking` | yes | — | — | the same |
| OpenRouter | `openai/gpt-oss-120b` | yes | 128K | — | gpt-oss without a GPU |
| 9router | `oc/muse-spark-1.3-contributor-free` | — | — | free | a free model with no provider account |
| 9router | `oc/muse-spark-1.2-contributor-free` | — | — | free | the same, older |

A dash means the provider does not publish the figure, or it varies by host.
The 9router rows are what answered without a connected provider on
29 September 2026; its free offerings change often. The offered list is the
`catalogue` in `src/kherad/infrastructure/config/defaults.yaml`.

## Recommended setups

The three screeners should come from **three different model families**. Three
copies of one model share the same blind spots, so their agreement is one
opinion counted three times. The review counts assessments as independent only
when three different models made them; a different focus or prompt on the same
model does not count.

A local model has to be installed on the endpoint first (for Ollama,
`ollama pull <model>`); the menu marks those that are not.

**Local only.**
Screening: `muse-glimmer-spec:latest`, `gpt-oss:120b`, `qwen3:32b`.
Full text: the same three. Extraction and risk of bias: `gpt-oss:120b`.

**Local plus free 9router models (no provider keys).**
Screening: `muse-glimmer-spec:latest`, `9router:oc/muse-spark-1.3-contributor-free`,
`qwen3:32b`. Keep the papers on this machine for any role where that matters
(full text, extraction): 9router forwards what it is sent.

**With OpenRouter or Gemini keys (no OpenAI or Anthropic key).**
Screening: `google:gemini-3.8-flash`, `openrouter:deepseek/deepseek-r1`, `gpt-oss:120b`.
Full text: `google:gemini-3.1-pro-preview`, `openrouter:qwen/qwen3-next-80b-a3b-thinking`, `gpt-oss:120b`.

**With OpenAI and Anthropic keys.**
Screening: `anthropic:claude-sonnet-5`, `openai:gpt-5.4`, `google:gemini-3.8-flash`.
Full text: `anthropic:claude-opus-5`, `openai:gpt-5.5`, `google:gemini-3.1-pro-preview`.
Extraction and risk of bias: `anthropic:claude-opus-5`.

## One call at a time to each external model

The three evaluators of a record are asked at the same time. External
providers limit calls per model, so two panel slots on the same external model
(9router, OpenRouter, OpenAI, Anthropic or Gemini) take turns, counted across
every panel the workspace runs. Different models, and the local endpoint, still
run together. Raise the limit with `KHERAD_EXTERNAL_CONCURRENCY` (default `1`,
read at start) if a provider allows more. A turn is waited for no longer than
the evaluator's own timeout.

This applies to the three-evaluator panel at screening and full-text
eligibility, including deliberation. Extraction, risk of bias, the planner and
vision make their own calls without it. The answers are the same either way,
because no evaluator sees another's; only the time differs.

## When a model keeps failing

One bad answer of each kind is repaired in the call itself: prose is asked
again for JSON, an empty answer is asked again after a pause, and an answer cut
off at its output budget is asked again, shorter, with twice the room (up to
32,000 tokens).

With phase agents on (`KHERAD_AGENTIC=1`), a model that still fails on an item
does not block the review. The agent moves the failing slots to another model,
or, at screening and full-text eligibility, sets the item aside for you with
the reason. If the agent stops instead, the runner moves each failed slot once
to a model it has not run on and assesses again, then sets the item aside if
that fails too. Extraction is retried on another model but never set aside,
and an outage of every provider still stops the review.

A slot may move to, in this order: that phase's own models, this workspace's
model (`KHERAD_LLM_MODEL`), and the **Fallback models** under *Protocol > Run
settings > Models* (`screening_policy.fallback_models`, up to five). A model
named only for another role is not used. Each substitution is recorded on the
vote it produced, and a panel whose substitute repeats another slot's model is
reported as not independent. Details:
[`phase-agents-v0.4.0.md`](phase-agents-v0.4.0.md).

## Not covered by the per-review slots

- **Opt-in phase agents** (`KHERAD_AGENTIC=1`) and **vision OCR**
  (`KHERAD_VISION_*`) still use the deployment's endpoint. Phase agents speak
  OpenAI tool calling, so they can be pointed at OpenAI through that endpoint's
  variables, but not at Claude.

Sources: [OpenAI models](https://developers.openai.com/api/docs/models/gpt-5.5),
[OpenAI lineup, Sep 2026](https://www.secondtalent.com/resources/every-openai-model-explained-compared/),
[Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai),
[Gemini 3.8 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash),
[Gemini 3 guide](https://ai.google.dev/gemini-api/docs/gemini-3),
[Muse Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-30B),
[open-weight reasoning models, 2026](https://huggingface.co/blog/daya-shankar/open-source-llm-models-to-run-locally),
[OpenRouter Qwen](https://openrouter.ai/qwen), [OpenRouter DeepSeek](https://openrouter.ai/deepseek).
