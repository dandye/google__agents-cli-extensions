# Coding Agent Guide

This is a Goose (`aaif-goose/goose`) project, not an ADK one: `app/agent.py`
declares `root_agent` (a `GooseAgentOptions`), `app/app_utils/goose.py` invokes
the `goose` CLI in headless `stream-json` mode, and `app/fast_api_app.py` serves
it over A2A. Read `.agents/skills/agents-cli-goose/SKILL.md` before changing any
of them.

> **Experimental.** Agent Runtime and Cloud Run are the supported targets. The
> default provider is Vertex AI (`GOOSE_PROVIDER=gcp_vertex_ai`,
> `GOOSE_MODEL=gemini-3.1-pro-preview`, `GOOGLE_CLOUD_LOCATION=global`).
> `agents-cli playground`, `eval dataset synthesize`, and `eval optimize` need
> ADK, so this project refuses them, as does `publish gemini` on Agent Runtime.

## The loop

1. Edit the recipe in `agent_config/recipes/default.yaml` or options/MCP servers
   in `app/agent.py`, and try it with `agents-cli run "prompt"`.
2. Write eval cases by hand in `tests/eval/datasets/`, then run
   `agents-cli eval generate` and `agents-cli eval grade` until it holds up.
   `agents-cli eval compare` shows regressions; `agents-cli eval analyze`
   clusters failures.
3. Run `uv run pytest` before deploying.
4. Run `agents-cli infra single-project --apply` and `agents-cli deploy` **only
   after the user approves them.**

## Rules

- Change only what was asked. Keep surrounding code, comments, and config values.
- **Never change the model** unless asked. Default is `gemini-3.1-pro-preview`
  on `GOOGLE_CLOUD_LOCATION=global` with `gcp_vertex_ai`.
- Keep served agent files (`recipes/`, `.goose/skills/`, `.agents/skills/`)
  under `agent_config/` so they stay separate from repo-root coding-assistant
  files (which `.dockerignore` excludes).
- Register MCP extensions explicitly in `app/agent.py`; do not rely on user
  profiles (`--no-profile` is always passed) and do not pass disallowed
  environment keys (`PATH`, `PYTHONPATH`, `LD_PRELOAD`, etc.) in stdio MCP env
  maps.
- Run Python through uv: `uv run python script.py`, after `agents-cli install`.
- Same error three times means fix the cause, not retry.
- Terraform 409: `terraform import`, don't recreate.
