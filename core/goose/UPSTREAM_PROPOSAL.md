# Upstream Proposal: Add `core/goose` Extension for Goose (`aaif-goose/goose`)

> Ready-to-file GitHub issue for `google/agents-cli-extensions` (per
> `CONTRIBUTING.md`, new extensions are proposed via issue rather than direct
> pull request).

## Issue Title

`[Extension Proposal] core/goose: Run and deploy Goose (aaif-goose/goose) agents with agents-cli`

## Issue Body

### Extension

New core extension: `core/goose`

### Summary

Add a `core/goose` template extension (mirroring `core/claude`) that brings
[Goose](https://github.com/aaif-goose/goose) agents into the `agents-cli`
lifecycle (`create`, `run`, `eval generate` / `eval grade`, `infra`, `deploy`,
`publish gemini`) on Cloud Run and Agent Runtime with no ADK dependency.

### Motivation

Teams building open-source, recipe-driven agents with Goose and MCP servers
currently have no turnkey path to evaluate, containerize, observe, and deploy
those agents onto Google Cloud using `agents-cli`. Following the same
`agents-cli-extension/v1alpha1` override architecture established by
`core/claude` lets Goose users reuse native `agents-cli` deployment, Terraform,
A2A serving, BigQuery Agent Analytics, and `eval grade` pipelines while keeping
their existing Goose recipes, skills, and MCP extensions intact.

### Proposed Architecture

- **Runtime adapter (`app/app_utils/goose.py`)**:
  - Executes the `goose` CLI in headless streaming mode:
    `goose run --text <prompt> --output-format stream-json --provider <provider> --model <model> --max-turns <n> --no-profile`
    with recipe (`--recipe`), system prompt (`--system`), named session resume
    (`--name <id> --resume`), and stdio/streamable-HTTP MCP extensions.
  - Defaults to Vertex AI (`GOOSE_PROVIDER=gcp_vertex_ai`,
    `GOOSE_MODEL=gemini-3.1-pro-preview`, `GOOGLE_CLOUD_LOCATION=global`) using
    Application Default Credentials, mirroring `GOOGLE_CLOUD_PROJECT` to
    `GCP_PROJECT_ID` and `GOOGLE_CLOUD_LOCATION` to `GCP_LOCATION`.
  - Sanitizes stdio MCP extension environment dictionaries against Goose's 31
    `Envs::DISALLOWED_KEYS` entries before launch and surfaces actionable
    `AgentError` diagnostics when `goose` is missing from `PATH`.
- **Serving & observability (`app/fast_api_app.py`)**:
  - Exposes `/health`, A2A JSON-RPC at `/a2a/{name}`, and Agent Runtime
    `:query` / `:streamQuery` endpoints.
  - Supports `in_memory`, `cloud_sql`, and `agent_platform_sessions` session
    backends plus Memory Bank (`supports_memory_bank: true`).
  - Emits OpenTelemetry traces and BigQuery Agent Analytics records matching
    `core/claude`'s schema.
- **Lifecycle overrides (`agents-cli-extension.yaml` + `scripts/`)**:
  - Overrides `run`, `eval.generate` (emitting `EvaluationDataset` traces
    compatible with `eval grade`), and `publish.gemini-enterprise` (A2A only).
  - Refuses ADK-only commands (`playground`, `eval.dataset`, `eval.optimize`)
    with clear explanations via `scripts/unsupported.py`.
- **Containerization (`template/Dockerfile`, `.dockerignore`)**:
  - `python:3.12-slim` + `uv` (`0.8.13`) + pinned Goose CLI release binary
    (`ARG GOOSE_VERSION`, optional `ARG GOOSE_SHA256` verification, and
    `goose --version` build check).
  - Preserves the `cookiecutter.agent_gateway` CA certificate bundle hook.
  - Ships `agent_config/` (`recipes/`, `.goose/skills/`, `.agents/skills/`)
    while excluding repo-root coding-assistant files (`/.goose`, `/.agents`,
    `/AGENTS.md`).
- **Starter agent & developer experience**:
  - `app/agent.py` exports `root_agent: GooseAgentOptions` wired to
    `agent_config/recipes/default.yaml` and a self-contained stdlib JSON-RPC
    stdio MCP sample (`app/weather_mcp.py`).
  - Includes `AGENTS.md` and `.agents/skills/agents-cli-goose/SKILL.md` for
    coding-agent workflows and migrating existing Goose recipe projects.

### Reference Implementation & Verification

A working reference implementation is available at
`dandye/google__agents-cli-extensions` under `core/goose/`:

```bash
agents-cli create my-agent --agent dandye/google__agents-cli-extensions/core/goose/template -d cloud_run
cd my-agent && agents-cli install
agents-cli run "What's the weather in San Francisco?"
```

Verification coverage in the reference branch mirrors `core/claude/tests/`:

- Contract tests for `templateconfig.yaml`, `agents-cli-extension.yaml`,
  `scripts/run.py`, `scripts/eval_generate.py`, `scripts/publish.py`, BigQuery
  analytics schema, and `app/app_utils/goose.py`.
- Template unit tests under `core/goose/template/tests/unit/test_agent.py`.
- Passes `make lint-check`, `make lint-templates`, `make lock-check`, and
  `uv run pytest`.

### Contributor Checklist

- [ ] Google CLA signed (`https://cla.developers.google.com/`)
- [ ] Apache 2.0 license headers on all repository files outside `core/goose/template/`
- [ ] Zero ADK dependencies; verified against `agents-cli >= 1.14, < 2`
- [ ] Contract and unit tests aligned with `core/claude`
