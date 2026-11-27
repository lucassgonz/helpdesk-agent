# Helpdesk Agent: tools, MCP, guardrails and evals

A customer-support agent built on Claude that answers from a help center, looks up customers in a CRM and opens tickets. The agent itself is the small part. Most of the code is what makes it safe to ship and to change: an **MCP server**, **guardrails**, **tracing with token cost**, and an **eval harness that gates CI**.

![CI](https://github.com/lucassgonz/helpdesk-agent/actions/workflows/ci.yml/badge.svg)

## Why this project

I've shipped AI assistants to production at work. The question I kept getting was "how do you know a prompt change didn't break something?" This repo is my answer:

- every behaviour that matters is an **eval case**, and CI fails when the pass rate drops
- every model and tool call is a **span** with tokens, latency and cost
- the risky stuff (card numbers, CPFs, prompt injection) is handled **in code**, before and after the model, not only by asking the model nicely

## Architecture

```mermaid
flowchart LR
  U[User / HTTP /chat] --> GI[Input guardrails<br/>PII redaction, injection check]
  GI -- blocked --> R[Safe reply]
  GI --> L{Agent loop<br/>max 8 steps}
  L -- messages + tools --> C[Claude API]
  C -- tool_use --> V[Pydantic validation]
  V --> T[search_docs / get_customer / create_ticket]
  T -- tool_result, PII scrubbed --> L
  C -- end_turn --> GO[Output guardrails] --> U
  L -. spans .-> TR[(traces.jsonl)]
  T <-. same toolbox .-> M[MCP server<br/>Claude Desktop, IDEs]
  E[Eval harness] --> L
```

## What's inside

| Piece | File | What it does |
|---|---|---|
| Tools | `tools.py` | Three tools, each with a Pydantic argument model. The same model generates the strict JSON schema the LLM sees and validates the call before it runs. `create_ticket` refuses unknown customers. |
| Agent loop | `agent.py` | Hand-written loop over the Messages API: tool errors go back to the model as `is_error` results so it can recover, parallel tool results return in one message, `refusal` and `pause_turn` are handled, and a hard limit of 8 steps stops runaway loops. |
| Guardrails | `guardrails.py` | Masks card numbers (only when Luhn-valid, so order ids survive) and CPFs (only when the check digits are valid). Blocks common prompt-injection phrasing in English and Portuguese before any model call. Scrubs tool output and the final answer too. |
| Retrieval | `data.py` | BM25 over markdown sections, with no embedding provider needed. For a few dozen articles it is exact and explainable; swapping in pgvector only touches `search`. |
| MCP server | `mcp_server.py` | Exposes the same toolbox over the Model Context Protocol (`helpdesk-mcp`, stdio), so Claude Desktop or an IDE agent gets the same validation as the in-house agent. |
| Tracing | `tracing.py` | One trace per turn, one span per LLM, tool or guardrail step, with input/output tokens, latency and USD cost. JSONL, with fields that mirror Langfuse so a migration is mechanical. |
| Evals | `evals.py`, `evals/cases.jsonl` | 12 cases tagged `knowledge`, `crm`, `action`, `guardrail`, `security`, `hallucination`. Deterministic graders (required/forbidden tools, substrings, flags) plus an **LLM-as-judge** with a per-case rubric and structured output (a parsed boolean, not a regex). Writes Markdown and JSON reports. |
| API | `api.py` | FastAPI `POST /chat` returning the answer, the tools used, guardrail flags and usage. |

## Two eval modes

| | Offline (CI, every PR) | Live (manual, before prompt/model changes) |
|---|---|---|
| Model | `ScriptedLLM`, a rule-based stand-in | Claude (`claude-opus-5-5` by default, `HELPDESK_MODEL` to override) |
| Tests | the harness: loop, tools, validation, guardrails, graders | the model's behaviour on real cases |
| Judge | skipped | Claude grades each answer against its rubric |
| Cost | free, about 1 second | a few cents per run |
| Gate | `--min-pass-rate 1.0` | `--min-pass-rate 0.9` |

The offline run doesn't prove the model is good. It proves the machinery around it still works, which is what breaks most often when you refactor. The live run is the one you trust before changing the system prompt.

## Model settings and why

- **Effort `medium`.** Support replies are routine, and a higher effort buys little here while adding latency. The judge runs at `low`, since it answers a yes/no question.
- **Server-side refusal fallback** (`fallbacks: "default"`). If a safety classifier declines a turn, the API re-runs it on a fallback model inside the same call, so a false positive doesn't end the conversation. The loop still handles a final `refusal`.
- **Strict tool schemas** (`strict: true`, `additionalProperties: false`), so tool arguments always match the schema. Pydantic still validates, because business rules such as "the customer must exist" are not expressible in JSON Schema.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest -q                                         # 26 tests, offline
helpdesk-eval                                     # offline eval report in reports/

export ANTHROPIC_API_KEY=...                      # or `ant auth login`
helpdesk-eval --live                              # real model + LLM judge
helpdesk-eval --live --tag guardrail --no-judge   # one slice, deterministic graders only

uvicorn helpdesk_agent.api:create_app --factory   # POST /chat {"message": "..."}
helpdesk-mcp                                      # MCP server on stdio
```

To use the MCP server from Claude Desktop, add it to `claude_desktop_config.json`:

```json
{ "mcpServers": { "helpdesk": { "command": "helpdesk-mcp" } } }
```

## What I'd add next

- Grow the case set from real (anonymised) conversations, and track pass rate per tag over time
- Ship traces to Langfuse or OpenTelemetry instead of a local file
- A human-approval step before `create_ticket` with `priority=high`
