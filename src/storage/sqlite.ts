import { closeSync, mkdirSync, openSync } from 'node:fs'
import { dirname } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import type { AgentCallLog, PolicyAction, SubagentConfigEntry, SubagentTraceStep } from '../types.js'

export interface PersistedSubagentRecord {
  readonly name: string
  readonly entry: SubagentConfigEntry
  readonly enabled: boolean
  readonly updatedAt: number
}

export interface AgentGatewayStorage {
  loadAgents(): PersistedSubagentRecord[]
  upsertAgent(record: PersistedSubagentRecord): void
  deleteAgent(name: string): void

  loadPolicies(): Record<string, PolicyAction>
  setPolicy(tool: string, policy: PolicyAction): void

  loadLogs(limit?: number): AgentCallLog[]
  appendLog(log: AgentCallLog): void

  close(): void
}

/**
 * SQLite-backed persistence for oh-agents Control Plane (subagents, policies, execution logs).
 */
export class SqliteAgentGatewayStorage implements AgentGatewayStorage {
  private readonly db: DatabaseSync

  constructor(dbPath: string) {
    if (dbPath !== ':memory:') {
      mkdirSync(dirname(dbPath), { recursive: true })
      closeSync(openSync(dbPath, 'a', 0o600))
    }
    this.db = new DatabaseSync(dbPath)
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      CREATE TABLE IF NOT EXISTS subagents (
        name TEXT PRIMARY KEY,
        config_json TEXT NOT NULL,
        enabled INTEGER NOT NULL DEFAULT 1,
        updated_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS agent_policies (
        tool TEXT PRIMARY KEY,
        policy TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS agent_logs (
        id TEXT PRIMARY KEY,
        timestamp INTEGER NOT NULL,
        client TEXT NOT NULL,
        agent TEXT NOT NULL,
        namespaced_tool TEXT NOT NULL,
        task TEXT NOT NULL,
        has_context INTEGER NOT NULL,
        files_json TEXT NOT NULL,
        turns INTEGER NOT NULL,
        tool_calls INTEGER NOT NULL,
        duration_ms INTEGER NOT NULL,
        is_error INTEGER NOT NULL,
        preview TEXT NOT NULL,
        steps_json TEXT
      );
      CREATE INDEX IF NOT EXISTS idx_agent_logs_ts ON agent_logs(timestamp DESC);
    `)
    try {
      this.db.exec('ALTER TABLE agent_logs ADD COLUMN steps_json TEXT')
    } catch {
      // Column already exists on migrated databases.
    }
  }

  loadAgents(): PersistedSubagentRecord[] {
    const rows = this.db
      .prepare('SELECT name, config_json, enabled, updated_at FROM subagents ORDER BY updated_at ASC')
      .all() as Array<{ name: string; config_json: string; enabled: number; updated_at: number }>
    return rows.map(r => ({
      name: r.name,
      entry: JSON.parse(r.config_json) as SubagentConfigEntry,
      enabled: Boolean(r.enabled),
      updatedAt: r.updated_at,
    }))
  }

  upsertAgent(record: PersistedSubagentRecord): void {
    this.db
      .prepare(
        `INSERT INTO subagents (name, config_json, enabled, updated_at)
         VALUES (?, ?, ?, ?)
         ON CONFLICT(name) DO UPDATE SET
           config_json = excluded.config_json,
           enabled = excluded.enabled,
           updated_at = excluded.updated_at`,
      )
      .run(record.name, JSON.stringify(record.entry), record.enabled ? 1 : 0, record.updatedAt)
  }

  deleteAgent(name: string): void {
    this.db.prepare('DELETE FROM subagents WHERE name = ?').run(name)
  }

  loadPolicies(): Record<string, PolicyAction> {
    const rows = this.db.prepare('SELECT tool, policy FROM agent_policies').all() as Array<{
      tool: string
      policy: PolicyAction
    }>
    const out: Record<string, PolicyAction> = {}
    for (const r of rows) out[r.tool] = r.policy
    return out
  }

  setPolicy(tool: string, policy: PolicyAction): void {
    this.db
      .prepare(
        `INSERT INTO agent_policies (tool, policy) VALUES (?, ?)
         ON CONFLICT(tool) DO UPDATE SET policy = excluded.policy`,
      )
      .run(tool, policy)
  }

  loadLogs(limit = 200): AgentCallLog[] {
    const rows = this.db
      .prepare(
        `SELECT id, timestamp, client, agent, namespaced_tool, task, has_context, files_json, turns, tool_calls, duration_ms, is_error, preview, steps_json
         FROM agent_logs ORDER BY timestamp DESC LIMIT ?`,
      )
      .all(limit) as Array<{
      id: string
      timestamp: number
      client: string
      agent: string
      namespaced_tool: string
      task: string
      has_context: number
      files_json: string
      turns: number
      tool_calls: number
      duration_ms: number
      is_error: number
      preview: string
      steps_json: string | null
    }>
    return rows.map(r => {
      const steps = r.steps_json ? (JSON.parse(r.steps_json) as SubagentTraceStep[]) : undefined
      return {
        id: r.id,
        timestamp: r.timestamp,
        client: r.client,
        agent: r.agent,
        namespacedTool: r.namespaced_tool,
        task: r.task,
        hasContext: Boolean(r.has_context),
        files: JSON.parse(r.files_json) as string[],
        turns: r.turns,
        toolCalls: r.tool_calls,
        durationMs: r.duration_ms,
        isError: Boolean(r.is_error),
        preview: r.preview,
        ...(steps && steps.length > 0 ? { steps } : {}),
      }
    })
  }

  appendLog(log: AgentCallLog): void {
    this.db
      .prepare(
        `INSERT OR REPLACE INTO agent_logs (id, timestamp, client, agent, namespaced_tool, task, has_context, files_json, turns, tool_calls, duration_ms, is_error, preview, steps_json)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        log.id,
        log.timestamp,
        log.client,
        log.agent,
        log.namespacedTool,
        log.task,
        log.hasContext ? 1 : 0,
        JSON.stringify(log.files),
        log.turns,
        log.toolCalls,
        log.durationMs,
        log.isError ? 1 : 0,
        log.preview,
        log.steps && log.steps.length > 0 ? JSON.stringify(log.steps) : null,
      )
  }

  close(): void {
    this.db.close()
  }
}
