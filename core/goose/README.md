# Goose extension

> **Experimental.** Agent Runtime and Cloud Run are the supported deployment targets.

Run a [Goose](https://github.com/aaif-goose/goose) agent through the `agents-cli` lifecycle: scaffold, run, evaluate, and deploy. The template scaffolds an agent that invokes the Goose CLI in headless `stream-json` mode against Gemini on Vertex AI and serves it over [A2A](https://a2a-protocol.org), with no ADK dependency. It overrides only the commands that depend on the framework, and the rest, such as `deploy`, `infra`, and `eval grade`, run natively.

| Command | Behavior in a Goose project |
|---------|-----------------------------|
| `run` | Runs `root_agent` locally via the `goose` CLI, or queries a deployed agent with `--url` and `--mode a2a\|adk`. |
| `eval generate` | Generates eval traces in the standard `EvaluationDataset` shape, so `eval grade` works unchanged. |
| `publish gemini` | Registers over A2A; refused on Agent Runtime, which needs ADK. |
| `playground`, `eval dataset`, `eval optimize` | Refused with an explanation: Goose CLI has no built-in dev UI, and the eval commands need an ADK agent. |

## Installation

Install [Agents CLI](https://github.com/google/agents-cli) and the [Goose CLI](https://github.com/block/goose/releases) (`goose` on `PATH` for local `run` and `eval generate`; container builds install a pinned release automatically). Then scaffold a project from the template:

```bash
agents-cli create my-agent --agent dandye/google__agents-cli-extensions/core/goose/template -d cloud_run
cd my-agent && agents-cli install
```

Append `@<tag|branch|sha>` to the template path to pin a version. The project's `agents-cli-extension.yaml` holds the overrides and is loaded automatically, so commit it.

Then try it:

```bash
agents-cli run "What's the weather in San Francisco?"
```

## Vertex AI prerequisites

The template defaults to Gemini on Vertex AI using Application Default Credentials (ADC):

- `GOOSE_PROVIDER=gcp_vertex_ai`
- `GOOSE_MODEL=gemini-3.1-pro-preview`
- `GOOGLE_CLOUD_LOCATION=global`
- `GOOGLE_CLOUD_PROJECT=<your-gcp-project-id>`

At runtime, the adapter mirrors `GOOGLE_CLOUD_PROJECT` to `GCP_PROJECT_ID` and `GOOGLE_CLOUD_LOCATION` to `GCP_LOCATION` (defaulting to `global`). For local runs and evaluations, authenticate with `gcloud auth application-default login` and ensure Vertex AI is enabled on your project. On Cloud Run and Agent Runtime, credentials come from the workload service account.

## Sessions and memory

Pass `--session-type agent_platform_sessions` or `--session-type cloud_sql` to `create` to persist conversations across instances and restarts (defaulting to `in_memory` on Cloud Run and `agent_platform_sessions` on Agent Runtime), and `--memory-bank` (Agents CLI 1.14.0 or later) to give the agent long-term memory of each user in Memory Bank.

The project's coding-agent guide (`AGENTS.md`) and skill (`.agents/skills/agents-cli-goose/SKILL.md`) cover recipes, skills, stdio and HTTP MCP servers, environment sanitization, and migrating an existing Goose recipe project.
