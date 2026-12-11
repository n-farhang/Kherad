# Data use and third-party models

Kherad is software you run yourself. It sends nothing to a model provider unless
you configure one, and it cannot control what a provider does with what it
receives. **Whoever runs a review is responsible for where its data goes, and
for having the right to send it there.**

This document is not legal advice. When in doubt, ask your institution's data
protection officer, library or ethics committee before configuring an external
model.

## What leaves the machine

| You configure | What it is sent |
| --- | --- |
| A model with a provider prefix: `openai:`, `anthropic:`, `google:`, `openrouter:` | whatever its role reads: the protocol and criteria; the titles and abstracts it screens; for full-text eligibility, extraction and risk of bias, the full text of each report; for synthesis and search, the extracted data and queries |
| A `9router:` model | the same, through a gateway on this machine that forwards it to the services behind it, which may be several and may change |
| `KHERAD_OCR=vision`, `KHERAD_VISION_TABLES=1` | page images of the PDFs, to the vision model configured (external unless it is local) |
| `KHERAD_OCR=mistral` | the PDF itself, to Mistral, or a one-page PDF of each page it is to read |
| Any `KHERAD_OCR` backend | scanned PDFs, pages without text, and pages whose text layer converted poorly (text lost, or glyphs that spell no words, as in equations set in a symbol font) |
| `KHERAD_OCR_ALL=1` | with any backend, every page of every PDF |
| Search and full-text retrieval | queries and identifiers (DOIs, PMIDs, titles) to the bibliographic databases and publishers; not your review's documents or decisions |

A model named without a provider prefix runs on this workspace's own endpoint
(Ollama, vLLM, LM Studio) and keeps everything on the machine, as long as that
endpoint is itself on the machine.

## Free models are paid for with data

Free models and free tiers -- the `*free*` models 9router offers by default,
free OpenRouter models, free trial keys and the like -- commonly log the
prompts they receive, may keep them indefinitely, may use them to train or
evaluate models, and may route them through providers you have not chosen.
Assume that anything sent to a free model can be kept, read and reused, and do
not send one anything you could not publish.

## Commercial APIs differ by plan and setting

Whether a paid provider retains your requests, for how long, who can read them,
and whether it trains on them depends on its current terms, your account type,
your region and your settings, and all of these change. Read them before
sending review material, and where the provider offers it, turn off training
on your data or use a zero-retention agreement. This project makes no claim
about any provider's practices.

## What you send may not be yours to send

- **Full texts** are usually copyrighted. A subscription or text-and-data-mining
  licence may forbid passing them to a third party, including a model provider.
- **Protocols, extracted data and decisions** may be unpublished or
  confidential.
- **Personal data.** A review that touches patient-level or other personal data
  is subject to data protection law (the GDPR and its equivalents) and to the
  terms of your ethics approval, which may forbid processing by a third party
  or outside your jurisdiction.

Complying with publisher licences, provider terms, data-protection rules and
your institution's policies is the responsibility of whoever runs the review.

## Keeping everything on this machine

- Use a local model: a bare model name, served by Ollama, vLLM or LM Studio
  running on this machine.
- Leave `KHERAD_OCR` unset, or set it to `paddle`; point any vision model at a
  local endpoint.
- Leave the `9router:` and provider-prefixed models unselected. The workspace
  says on the Protocol page which providers a review uses, and asks once in each
  browser before a choice of a third-party provider is saved.

## What Kherad does, and does not do

Kherad records which model assessed each record, so a review can say afterwards
where its documents went. It wraps third-party text in a delimited block and
verifies every quotation a model returns against the source. It does not
redact, anonymise or filter what it sends: a model is given what its role needs
to read.

Kherad is provided as is, without warranty of any kind, under the
[MIT License](../LICENSE). Its authors and contributors are not responsible for
data you choose to send to a third party, or for how that party uses it.
