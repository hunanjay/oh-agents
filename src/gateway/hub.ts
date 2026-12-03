import { randomUUID } from 'node:crypto'
import { runIsolatedSubagent, type SubagentRunnerOptions } from '../runner/subagent.js'
import type { AgentGatewayStorage } from '../storage/sqlite.js'
import {
  SUBAGENT_HANDOFF_SCHEMA,
  formatNamespacedAgent,
  parseNamespacedAgent,
  type ActiveSubagentRun,
  type AgentCallLog,
  type AgentToolSchema,
  type ExposureMode,
  type PolicyAction,
  type RouteHandoffPayload,
  type SubagentConfigEntry,
  type SubagentExecutionResult,
  type SubagentProgressEvent,
  type SubagentStatus,
  type SubagentTraceStep,
} from '../types.js'

interface RegisteredSubagent {
  readonly name: string
  entry: SubagentConfigEntry
  enabled: boolean
  runCount: number
  errorCount: number
  totalDurationMs: number
  lastDurationMs?: number
  totalTokens: number
  lastError?: string
}

export const AGENT_META_TOOLS: readonly AgentToolSchema[] = [
  {
    name: 'agent_list',
    agent: 'agent_hub',
    mode: 'eager',
    enabled: true,
    policy: 'allow',
    parallel: true,
    description:
      'List or search available specialist Subagents (including lazy-loaded subagents) without loading all schemas.',
    inputSchema: {
      type: 'object',
      properties: {
        query: {
          type: 'string',
          description: 'Optional case-insensitive keyword filter for subagent name or description',
        },
      },
      additionalProperties: false,
    },
    callCount: 0,
    errorCount: 0,
    avgLatencyMs: 0,
  },
  {
    name: 'agent_describe',
    agent: 'agent_hub',
    mode: 'eager',
    enabled: true,
    policy: 'allow',
    parallel: true,
    description:
      'Inspect a specialist Subagent (system role, allowed tools, parallel capability, and handoff input schema) by name (e.g. "coder" or "agent__coder").',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'Subagent name, e.g. "coder" or "agent__coder"' },
      },
      required: ['name'],
      additionalProperties: false,
    },
    callCount: 0,
    errorCount: 0,
    avgLatencyMs: 0,
  },
  {
    name: 'agent_delegate',
    agent: 'agent_hub',
    mode: 'eager',
    enabled: true,
    policy: 'ask',
    parallel: false,
    description:
      'Delegate a self-contained sub-task to any active Subagent (especially lazy-loaded subagents). Subagents do NOT share chat history; pass all required context in `context` and `files`.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'Target subagent name, e.g. "coder" or "agent__coder"' },
        task: { type: 'string', minLength: 1, description: 'Clear, self-contained task instruction for the subagent' },
        context: {
          type: 'string',
          description: 'Relevant background context, constraints, and findings from the Route Agent',
        },
        files: {
          type: 'array',
          items: { type: 'string' },
          description: 'Optional relative file paths the subagent should inspect first',
        },
      },
      required: ['name', 'task'],
      additionalProperties: false,
    },
    callCount: 0,
    errorCount: 0,
    avgLatencyMs: 0,
  },
]

/**
 * Core Subagent Gateway Control Plane Hub:
 * Manages specialist Subagents (`agent__<name>`), enforces context-isolated Route -> Subagent handoffs,
 * supports Eager & Lazy exposure modes, policies, telemetry, and execution logs.
 */
export class AgentHub {
  private readonly subagents = new Map<string, RegisteredSubagent>()
  private readonly policies = new Map<string, PolicyAction>()
  private readonly logs: AgentCallLog[] = []
  private readonly maxLogs = 200
  private readonly activeRuns = new Map<string, ActiveSubagentRun>()
  private readonly progressListeners = new Set<(event: SubagentProgressEvent) => void>()
  readonly startedAt = Date.now()

  constructor(
    private readonly storage?: AgentGatewayStorage,
    private readonly runnerOptions: SubagentRunnerOptions = {},
  ) {
    if (storage) {
      for (const [tool, policy] of Object.entries(storage.loadPolicies())) {
        this.policies.set(tool, policy)
      }
      for (const log of storage.loadLogs(this.maxLogs)) {
        this.logs.push(log)
      }
    }
  }

  listActiveRuns(): ActiveSubagentRun[] {
    return [...this.activeRuns.values()].sort((a, b) => a.startedAt - b.startedAt)
  }

  onProgress(listener: (event: SubagentProgressEvent) => void): () => void {
    this.progressListeners.add(listener)
    return () => {
      this.progressListeners.delete(listener)
    }
  }

  private emitProgress(event: SubagentProgressEvent): void {
    this.runnerOptions.onProgress?.(event)
    for (const listener of this.progressListeners) {
      try {
        listener(event)
      } catch {
        // Isolate listener failures from subagent execution.
      }
    }
  }

  register(name: string, entry: SubagentConfigEntry, enabled = true, persist = true): this {
    const cleanName = name.replace(/^agent__/, '').trim()
    if (!/^[a-zA-Z0-9_-]+$/.test(cleanName) || cleanName.includes('__')) {
      throw new Error(`Invalid subagent name "${name}": must match /^[a-zA-Z0-9_-]+$/ without "__"`)
    }
    const namespaced = formatNamespacedAgent(cleanName)
    if (entry.policy) {
      this.policies.set(namespaced, entry.policy)
      if (persist) this.storage?.setPolicy(namespaced, entry.policy)
    }

    const existing = this.subagents.get(cleanName)
    this.subagents.set(cleanName, {
      name: cleanName,
      entry,
      enabled,
      runCount: existing?.runCount ?? 0,
      errorCount: existing?.errorCount ?? 0,
      totalDurationMs: existing?.totalDurationMs ?? 0,
      ...(existing?.lastDurationMs !== undefined ? { lastDurationMs: existing.lastDurationMs } : {}),
      totalTokens: existing?.totalTokens ?? 0,
    })

    if (persist) {
      this.persistAgent(cleanName)
    }
    return this
  }

  private persistAgent(name: string): void {
    if (!this.storage) return
    const item = this.subagents.get(name)
    if (!item) return
    const namespaced = formatNamespacedAgent(name)
    this.storage.upsertAgent({
      name,
      entry: {
        ...item.entry,
        mode: item.entry.mode ?? 'eager',
        policy: this.getPolicy(namespaced),
      },
      enabled: item.enabled,
      updatedAt: Date.now(),
    })
  }

  enableAgent(name: string): SubagentStatus {
    const clean = name.replace(/^agent__/, '')
    const item = this.subagents.get(clean)
    if (!item) throw new Error(`Subagent "${clean}" is not registered`)
    item.enabled = true
    delete item.lastError
    this.persistAgent(clean)
    return this.getAgentStatus(clean)!
  }

  disableAgent(name: string): SubagentStatus {
    const clean = name.replace(/^agent__/, '')
    const item = this.subagents.get(clean)
    if (!item) throw new Error(`Subagent "${clean}" is not registered`)
    item.enabled = false
    this.persistAgent(clean)
    return this.getAgentStatus(clean)!
  }

  removeAgent(name: string): boolean {
    const clean = name.replace(/^agent__/, '')
    const deleted = this.subagents.delete(clean)
    if (deleted) {
      this.storage?.deleteAgent(clean)
    }
    return deleted
  }

  updateAgent(
    name: string,
    patch: Partial<SubagentConfigEntry> & { enabled?: boolean },
  ): SubagentStatus {
    const clean = name.replace(/^agent__/, '')
    const item = this.subagents.get(clean)
    if (!item) throw new Error(`Subagent "${clean}" is not registered`)
    item.entry = {
      ...item.entry,
      ...(patch.description !== undefined ? { description: patch.description } : {}),
      ...(patch.systemPrompt !== undefined ? { systemPrompt: patch.systemPrompt } : {}),
      ...(patch.mode !== undefined ? { mode: patch.mode } : {}),
      ...(patch.policy !== undefined ? { policy: patch.policy } : {}),
      ...(patch.parallel !== undefined ? { parallel: patch.parallel } : {}),
      ...(patch.provider !== undefined ? { provider: patch.provider } : {}),
      ...(patch.model !== undefined ? { model: patch.model } : {}),
      ...(patch.thinking !== undefined ? { thinking: patch.thinking } : {}),
      ...(patch.maxTurns !== undefined ? { maxTurns: patch.maxTurns } : {}),
      ...(patch.allowedTools !== undefined ? { allowedTools: patch.allowedTools } : {}),
    }
    if (patch.enabled !== undefined) {
      item.enabled = patch.enabled
    }
    if (patch.policy !== undefined) {
      this.setPolicy(formatNamespacedAgent(clean), patch.policy)
    }
    this.persistAgent(clean)
    return this.getAgentStatus(clean)!
  }

  setPolicy(namespacedTool: string, policy: PolicyAction): void {
    const key = namespacedTool.startsWith('agent__') || namespacedTool.startsWith('agent_')
      ? namespacedTool
      : formatNamespacedAgent(namespacedTool)
    this.policies.set(key, policy)
    this.storage?.setPolicy(key, policy)
    const subName = parseNamespacedAgent(key)
    if (subName && this.subagents.has(subName)) {
      const sub = this.subagents.get(subName)!
      sub.entry = { ...sub.entry, policy }
      this.persistAgent(subName)
    }
  }

  getPolicy(namespacedTool: string): PolicyAction {
    if (this.policies.has(namespacedTool)) return this.policies.get(namespacedTool)!
    const subName = parseNamespacedAgent(namespacedTool)
    if (subName) {
      return this.subagents.get(subName)?.entry.policy ?? 'allow'
    }
    return 'allow'
  }

  getAllPolicies(): Record<string, PolicyAction> {
    const out: Record<string, PolicyAction> = Object.fromEntries(this.policies.entries())
    for (const sub of this.subagents.values()) {
      const namespaced = formatNamespacedAgent(sub.name)
      out[namespaced] ??= sub.entry.policy ?? 'allow'
    }
    return out
  }

  getAgentStatus(name: string): SubagentStatus | undefined {
    const clean = name.replace(/^agent__/, '')
    const item = this.subagents.get(clean)
    if (!item) return undefined
    const namespacedName = formatNamespacedAgent(item.name)
    const mode: ExposureMode = item.entry.mode ?? 'eager'
    const policy: PolicyAction = this.getPolicy(namespacedName)
    const parallel = item.entry.parallel ?? false
    const maxTurns = item.entry.maxTurns ?? 12
    const allowedTools = item.entry.allowedTools ?? ['read', 'glob', 'grep']
    const avgDurationMs =
      item.runCount > 0 ? Math.round(item.totalDurationMs / item.runCount) : (item.lastDurationMs ?? 0)

    return {
      ...item.entry,
      name: item.name,
      namespacedName,
      mode,
      policy,
      parallel,
      maxTurns,
      allowedTools,
      state: item.enabled ? 'active' : 'disabled',
      enabled: item.enabled,
      runCount: item.runCount,
      errorCount: item.errorCount,
      avgDurationMs,
      ...(item.lastDurationMs !== undefined ? { lastDurationMs: item.lastDurationMs } : {}),
      totalTokens: item.totalTokens,
      ...(item.lastError ? { lastError: item.lastError } : {}),
    }
  }

  listAgents(): SubagentStatus[] {
    return [...this.subagents.keys()].map(name => this.getAgentStatus(name)!)
  }

  listCatalogTools(includeDisabled = false): AgentToolSchema[] {
    const out: AgentToolSchema[] = []
    for (const status of this.listAgents()) {
      if (!status.enabled && !includeDisabled) continue
      const toolsTag = status.allowedTools.join(', ')
      out.push({
        name: status.namespacedName,
        agent: status.name,
        mode: status.mode,
        enabled: status.enabled,
        policy: status.policy,
        parallel: status.parallel,
        description: `[Subagent: ${status.name}] ${status.description} (Isolated context; allowed tools: ${toolsTag})`,
        inputSchema: SUBAGENT_HANDOFF_SCHEMA,
        callCount: status.runCount,
        errorCount: status.errorCount,
        avgLatencyMs: status.avgDurationMs,
      })
    }
    return out
  }

  listTools(includeMetaTools?: boolean): AgentToolSchema[] {
    const catalog = this.listCatalogTools(false)
    const eager = catalog.filter(t => t.mode === 'eager')
    const hasLazy = includeMetaTools ?? catalog.some(t => t.mode === 'lazy')
    return hasLazy ? [...eager, ...AGENT_META_TOOLS] : eager
  }

  listLogs(limit = 100): AgentCallLog[] {
    return this.logs.slice(0, limit)
  }

  async callTool(
    toolName: string,
    args: Record<string, unknown> = {},
    options: {
      signal?: AbortSignal
      client?: string
      cwd?: string
      routeProvider?: RouteHandoffPayload['routeProvider']
    } = {},
  ): Promise<SubagentExecutionResult> {
    const startedAt = performance.now()
    const client = options.client || 'OpenHarness Route Agent'

    if (toolName === 'agent_list') {
      const query = typeof args['query'] === 'string' ? args['query'].trim().toLowerCase() : ''
      const agents = this.listAgents().filter(a => a.enabled)
      const matched = agents.filter(
        a => !query || `${a.name} ${a.description} ${a.allowedTools.join(' ')}`.toLowerCase().includes(query),
      )
      const text =
        matched.length === 0
          ? 'No active subagents matched.'
          : matched
              .map(
                a =>
                  `- ${a.namespacedName} (mode=${a.mode}, parallel=${a.parallel}, tools=[${a.allowedTools.join(', ')}]): ${a.description}`,
              )
              .join('\n')
      const durationMs = Math.max(1, Math.round(performance.now() - startedAt))
      this.recordLog(client, 'agent_hub', toolName, query || 'list all', false, [], 1, 0, durationMs, false, text)
      return { content: text, turns: 1, durationMs, toolCalls: 0, inputTokens: 0, outputTokens: 0 }
    }

    if (toolName === 'agent_describe') {
      const rawTarget = typeof args['name'] === 'string' ? args['name'].trim() : ''
      const clean = rawTarget.replace(/^agent__/, '')
      const status = this.getAgentStatus(clean)
      const durationMs = Math.max(1, Math.round(performance.now() - startedAt))
      if (!status || !status.enabled) {
        const msg = `Subagent not found or disabled: "${rawTarget}"`
        this.recordLog(client, 'agent_hub', toolName, rawTarget, false, [], 0, 0, durationMs, true, msg)
        return { content: msg, isError: true, turns: 0, durationMs, toolCalls: 0, inputTokens: 0, outputTokens: 0 }
      }
      const text = JSON.stringify(
        {
          name: status.namespacedName,
          agent: status.name,
          mode: status.mode,
          policy: status.policy,
          parallel: status.parallel,
          maxTurns: status.maxTurns,
          allowedTools: status.allowedTools,
          description: status.description,
          inputSchema: SUBAGENT_HANDOFF_SCHEMA,
        },
        null,
        2,
      )
      this.recordLog(client, 'agent_hub', toolName, rawTarget, false, [], 1, 0, durationMs, false, text)
      return { content: text, turns: 1, durationMs, toolCalls: 0, inputTokens: 0, outputTokens: 0 }
    }

    if (toolName === 'agent_delegate') {
      const rawTarget = typeof args['name'] === 'string' ? args['name'].trim() : ''
      const clean = rawTarget.replace(/^agent__/, '')
      if (!clean) {
        return {
          content: 'Missing target subagent "name" for agent_delegate',
          isError: true,
          turns: 0,
          durationMs: 1,
          toolCalls: 0,
          inputTokens: 0,
          outputTokens: 0,
        }
      }
      return this.callTool(formatNamespacedAgent(clean), args, options)
    }

    const agentName = parseNamespacedAgent(toolName)
    if (!agentName) {
      return {
        content: `Invalid subagent tool name "${toolName}": expected "agent__<name>"`,
        isError: true,
        turns: 0,
        durationMs: 1,
        toolCalls: 0,
        inputTokens: 0,
        outputTokens: 0,
      }
    }

    const item = this.subagents.get(agentName)
    if (!item || !item.enabled) {
      return {
        content: `Subagent "${agentName}" is not registered or currently disabled`,
        isError: true,
        turns: 0,
        durationMs: 1,
        toolCalls: 0,
        inputTokens: 0,
        outputTokens: 0,
      }
    }

    const namespaced = formatNamespacedAgent(agentName)
    if (this.getPolicy(namespaced) === 'deny') {
      const msg = `Subagent "${namespaced}" is denied by gateway policy`
      this.recordLog(client, agentName, namespaced, String(args['task'] ?? ''), false, [], 0, 0, 1, true, msg)
      return { content: msg, isError: true, turns: 0, durationMs: 1, toolCalls: 0, inputTokens: 0, outputTokens: 0 }
    }

    const task = typeof args['task'] === 'string' ? args['task'].trim() : ''
    if (!task) {
      return {
        content: `Subagent "${namespaced}" requires a non-empty "task" instruction`,
        isError: true,
        turns: 0,
        durationMs: 1,
        toolCalls: 0,
        inputTokens: 0,
        outputTokens: 0,
      }
    }

    const context = typeof args['context'] === 'string' ? args['context'] : undefined
    const files = Array.isArray(args['files'])
      ? args['files'].filter((f): f is string => typeof f === 'string')
      : []

    const handoff: RouteHandoffPayload = {
      task,
      ...(context !== undefined ? { context } : {}),
      ...(files.length > 0 ? { files } : {}),
      ...(options.cwd ? { cwd: options.cwd } : {}),
      ...(options.routeProvider ? { routeProvider: options.routeProvider } : {}),
    }

    const runId = `subrun_${randomUUID().slice(0, 8)}`
    const now = Date.now()
    this.activeRuns.set(runId, {
      runId,
      agent: agentName,
      task: task.length > 160 ? `${task.slice(0, 160)}...` : task,
      startedAt: now,
      turns: 0,
      toolCalls: 0,
      lastEventAt: now,
    })

    try {
      const res = await runIsolatedSubagent(
        agentName,
        item.entry,
        handoff,
        {
          ...this.runnerOptions,
          runId,
          onProgress: event => {
            const current = this.activeRuns.get(runId)
            if (current) {
              this.activeRuns.set(runId, {
                ...current,
                turns: event.turn ?? current.turns,
                toolCalls: event.type === 'tool/result' ? current.toolCalls + 1 : current.toolCalls,
                ...(event.tool ? { lastTool: event.tool } : current.lastTool ? { lastTool: current.lastTool } : {}),
                lastEventAt: event.timestamp,
              })
            }
            this.emitProgress(event)
          },
        },
        options.signal,
      )
      item.runCount++
      if (res.isError) item.errorCount++
      item.totalDurationMs += res.durationMs
      item.lastDurationMs = res.durationMs
      item.totalTokens += res.inputTokens + res.outputTokens
      delete item.lastError

      this.recordLog(
        client,
        agentName,
        namespaced,
        task,
        Boolean(context?.trim()),
        files,
        res.turns,
        res.toolCalls,
        res.durationMs,
        Boolean(res.isError),
        res.content,
        res.steps,
      )
      return res
    } catch (error) {
      const durationMs = Math.max(1, Math.round(performance.now() - startedAt))
      const msg = error instanceof Error ? error.message : String(error)
      item.runCount++
      item.errorCount++
      item.totalDurationMs += durationMs
      item.lastDurationMs = durationMs
      item.lastError = msg
      const errText = `Subagent "${namespaced}" failed: ${msg}`
      this.recordLog(client, agentName, namespaced, task, Boolean(context?.trim()), files, 0, 0, durationMs, true, errText)
      return {
        content: errText,
        isError: true,
        turns: 0,
        durationMs,
        toolCalls: 0,
        inputTokens: 0,
        outputTokens: 0,
      }
    } finally {
      this.activeRuns.delete(runId)
    }
  }

  private recordLog(
    client: string,
    agent: string,
    namespacedTool: string,
    task: string,
    hasContext: boolean,
    files: readonly string[],
    turns: number,
    toolCalls: number,
    durationMs: number,
    isError: boolean,
    output: string,
    steps?: readonly SubagentTraceStep[],
  ): void {
    const logEntry: AgentCallLog = {
      id: `sub_${randomUUID().slice(0, 8)}`,
      timestamp: Date.now(),
      client,
      agent,
      namespacedTool,
      task: task.length > 160 ? `${task.slice(0, 160)}...` : task,
      hasContext,
      files,
      turns,
      toolCalls,
      durationMs,
      isError,
      preview: output.length > 260 ? `${output.slice(0, 260)}...` : output,
      ...(steps && steps.length > 0 ? { steps } : {}),
    }
    this.logs.unshift(logEntry)
    if (this.logs.length > this.maxLogs) {
      this.logs.length = this.maxLogs
    }
    this.storage?.appendLog(logEntry)
  }
}
