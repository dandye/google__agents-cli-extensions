---
name: agents-cli-goose
description: >
  Use when working in this project — editing recipes, skills, MCP extensions,
  running, evaluating, serving, or deploying the agent — or when guidance
  mentions ADK, LlmAgent, google.adk, adk web, or an ADK runner. This project is
  a Goose (aaif-goose/goose) agent scaffolded by agents-cli, so ADK-specific
  instructions do not apply.
---

# Goose project (agents-cli)

The agent is a `GooseAgentOptions` exported as `root_agent` from `app/agent.py`.
There is no `google.adk` dependency and no ADK runner. Other
`google-agents-cli-*` skills assume ADK; where they describe the agent itself,
this skill wins.

**Experimental.** Deploy to `agent_runtime` or `cloud_run`. The default provider
is `gcp_vertex_ai` with `gemini-3.1-pro-preview` on `GOOGLE_CLOUD_LOCATION=global`.

## What ADK guidance maps to here

| ADK guidance | This project |
|---|---|
| `LlmAgent`, `Agent` | `GooseAgentOptions(provider=..., model=..., recipe_path=..., ...)` assigned to `root_agent` |
| `Agent(name=...)` | `AGENT_NAME` in `app/app_utils/settings.py`; keep it equal to `create_params.root_agent_name` in `agents-cli-manifest.yaml` |
| `google.adk.tools`, `FunctionTool` | Stdio or streamable HTTP MCP extensions configured on `GooseAgentOptions` (see `app/weather_mcp.py`) |
| `adk web`, `agents-cli playground` | Unavailable (Goose CLI has no dev UI). Use `agents-cli run`, or `uv run uvicorn app.fast_api_app:app --port 8080` |
| ADK runner behind `agents-cli run` | `agents-cli run` invokes `goose run --output-format stream-json --no-profile` via `app/app_utils/goose.py` |
| `agents-cli eval dataset synthesize`, `eval optimize` | Unavailable: both drive the agent through ADK. The command says so and exits |
| `agents-cli eval generate --url` | Unavailable: `eval generate` runs `root_agent` locally and emits `EvaluationDataset` traces for `eval grade` |
| ADK sessions | Goose named sessions (`--name <id> --resume`), mapped per A2A conversation; pick `--session-type` (`agent_platform_sessions`, `cloud_sql`, or `in_memory`) |

## The contract

- `app/agent.py` exports `root_agent: GooseAgentOptions`. Edit it to change the
  recipe path, system prompt, `max_turns`, or MCP extensions.
- `app/app_utils/goose.py` builds the `goose` CLI invocation, sanitizes
  extension env vars, mirrors `GOOGLE_CLOUD_PROJECT`/`GOOGLE_CLOUD_LOCATION` to
  `GCP_PROJECT_ID`/`GCP_LOCATION`, and parses `stream-json` events. Leave
  `app/app_utils/` alone unless extending runtime plumbing.
- `agent_config/` holds the served agent's recipes (`agent_config/recipes/`),
  skills (`agent_config/.goose/skills/`, `agent_config/.agents/skills/`), and
  optional specialist profiles (`agent_config/.goose/agents/`). Root `/.goose`,
  `/.agents`, and `/AGENTS.md` are excluded by `.dockerignore`.
- `app/fast_api_app.py` exposes `app`. Every deployment target runs
  `uvicorn app.fast_api_app:app`.

## Configuring recipes and skills

### Recipes

`agent_config/recipes/default.yaml` is loaded when `recipe_path` exists on
`root_agent`:

```yaml
version: "1.0.0"
title: "My Assistant"
description: "Concise summary of the recipe."
instructions: >-
  Clear system instructions for the agent.
settings:
  goose_provider: "gcp_vertex_ai"
  goose_model: "gemini-3.1-pro-preview"
  max_turns: 10
```

Because `app/app_utils/goose.py` always passes `--no-profile`, recipe settings
and `GooseAgentOptions` are the single source of truth across local runs and
containers.

### Skills

Place agent skills under `agent_config/.goose/skills/<skill-name>/SKILL.md` or
`agent_config/.agents/skills/<skill-name>/SKILL.md`. Goose's built-in `summon`
extension discovers skills from these directories inside the container working
tree without mixing them with repo-root coding-assistant skills.

## Configuring MCP servers

### Stdio MCP servers

Register local stdio MCP servers on `root_agent` (passed to Goose via
`--with-extension`). The starter template wires `app/weather_mcp.py` as a
minimal JSON-RPC stdio server runnable via `python -m app.weather_mcp`. If a
stdio server uses `npx`, uncomment the Node.js install block in `Dockerfile`.

### Streamable HTTP MCP servers

Register remote streamable HTTP MCP endpoints on `root_agent` (passed to Goose
via `--with-streamable-http-extension`). Pass credentials or API keys via
`agents-cli deploy --secrets`, never committed `.env` files.

## `Envs::DISALLOWED_KEYS` gotchas

Goose enforces `Envs::DISALLOWED_KEYS` (31 security-sensitive environment
variables) on stdio MCP extension subprocesses and refuses to launch extensions
that override them. Blocked keys include:

- Execution path and loader injection: `PATH`, `LD_LIBRARY_PATH`, `LD_PRELOAD`,
  `DYLD_LIBRARY_PATH`, `DYLD_INSERT_LIBRARIES`, `DYLD_FRAMEWORK_PATH`
- Language runtime injection: `PYTHONPATH`, `PYTHONSTARTUP`, `PYTHONHOME`,
  `NODE_OPTIONS`, `NODE_PATH`, `RUBYOPT`, `RUBYLIB`, `PERL5OPT`, `PERL5LIB`,
  `JAVA_TOOL_OPTIONS`, `_JAVA_OPTIONS`, `CLASSPATH`
- Shell startup hooks: `PROMPT_COMMAND`, `BASH_ENV`, `ENV`, `ZDOTDIR`,
  `SHELLOPTS`, `BASHOPTS`, `IFS`, `CDPATH`

`sanitize_extension_envs()` in `app/app_utils/goose.py` strips
`DISALLOWED_ENV_KEYS` before passing env maps to Goose. Avoid relying on
`PYTHONPATH` or `PATH` overrides in MCP extension configs: invoke Python tools
with `sys.executable -m <package.module>` (or `uv run`) and use absolute binary
paths instead.

## Migrating an existing Goose recipe project

1. Scaffold a project with `agents-cli create` using this template and run
   `agents-cli install`.
2. Copy your recipe YAML into `agent_config/recipes/default.yaml` and verify
   `settings.goose_provider: "gcp_vertex_ai"` and
   `settings.goose_model: "gemini-3.1-pro-preview"`.
3. Move any runtime skills into `agent_config/.goose/skills/` (or
   `agent_config/.agents/skills/`).
4. Translate extensions from `~/.config/goose/config.yaml` or profiles into
   explicit stdio or streamable HTTP extensions in `app/agent.py` (user profiles
   are ignored because `--no-profile` is set).
5. Remove any disallowed env keys from stdio extension configs (use explicit
   module/binary paths instead of `PYTHONPATH`/`PATH`).
6. Test locally with `agents-cli run "<prompt>"` and `-v` to inspect tool calls.
7. Add evaluation cases in `tests/eval/datasets/`, run `agents-cli eval generate`
   and `agents-cli eval grade`, then deploy with `agents-cli deploy`.

## Commands

```bash
agents-cli install                         # uv sync
agents-cli run "hello"                     # run root_agent locally; prints a session id
agents-cli run "and?" --session-id <id>    # continue that conversation
agents-cli run "hello" -v                  # print tool calls as JSON to stderr
agents-cli eval generate --dataset tests/eval/datasets/basic-dataset.json -o tests/eval/output/
agents-cli eval grade --traces tests/eval/output/<dataset>.json --config tests/eval/eval_config.yaml
agents-cli deploy
```

`run`, `eval generate`, `publish gemini`, `playground`, `eval dataset`, and
`eval optimize` are overridden by `agents-cli-extension.yaml` at the project
root. Prefix any command with `AGENTS_CLI_DISABLE_OVERRIDES=1` to reach the
built-in command instead.

## Common mistakes

- Running `agents-cli run` without the `goose` binary installed on `PATH`.
- Putting served agent recipes or skills at repo root `/.goose` or `/.agents`
  (excluded by `.dockerignore`) instead of `agent_config/`.
- Relying on local `~/.config/goose/profiles.yaml` settings that are skipped
  under `--no-profile`.
- Setting `PYTHONPATH` or `PATH` inside a stdio MCP extension's env dict
  (stripped by `sanitize_extension_envs` / rejected by `Envs::DISALLOWED_KEYS`).
- Renaming `root_agent` or `app`, which breaks `run`, `eval generate`, and
  `deploy`.
- Reaching for `eval dataset synthesize` or `eval optimize`: both require ADK.
  Write cases in `tests/eval/datasets/` and use `eval generate` + `eval grade`.
