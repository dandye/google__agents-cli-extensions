# Agent configuration

This directory holds the served Goose agent's configuration so it stays separate from any coding assistant files at the repository root:

- `recipes/default.yaml` — default Goose recipe loaded by `app/agent.py`.
- `.goose/skills/` and `.agents/skills/` — skills discovered by Goose's built-in `summon` extension.
- `.goose/agents/` and `.agents/agents/` — optional custom specialist agent profiles.
