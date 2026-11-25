<div align="center">

# oh-agents

### Standalone Subagent Gateway & Control Plane for OpenHarness.

Route Agent + Isolated Subagent architecture with Eager/Lazy exposure, tool-sandboxed workers, parallel fan-out, and SQLite telemetry.

</div>

---

## Architecture: Route Agent + Isolated Subagents

**oh-agents** (`http://127.0.0.1:4091`) runs alongside **OpenHarness** (`:3090`) and **oh-mcp** (`:4090`) as a dedicated Subagent Gateway:

- **Zero Shared Conversation History** — Subagents never inherit or pollute the Route Agent's chat history, nor do they share context with each other. The Route Agent explicitly passes `{ task, context, files }` on each delegation, and receives only the Subagent's synthesized report.
- **Per-Subagent Tool Sandboxing & Models** — Each Subagent defines its own `systemPrompt`, `allowedTools` whitelist (e.g. `["read", "glob", "grep"]`), `maxTurns`, and optional `provider` / `model`.
- **Eager & Lazy Exposure** — High-frequency Subagents (`eager`) mount directly as `agent__<name>` tools; specialized Subagents (`lazy`) hide behind `agent_list`, `agent_describe`, and `agent_delegate`.
- **Parallel Fan-Out** — Read-only Subagents (`parallel: true`) run concurrently inside OpenHarness's bounded rolling pool when the Route Agent delegates multiple sub-tasks in a single turn.

## Quick Start

```sh
npm install
npm run typecheck
npm test
npm start
```
