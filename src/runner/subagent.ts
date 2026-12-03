import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import {
  AnthropicProvider,
  CredentialStore,
  DeepSeekProvider,
  EventBus,
  McpGatewayClient,
  OpenAICompatibleProvider,
  ReplayProvider,
  RulePolicy,
  ToolRegistry,
  createPiTools,
  run,
  type ArgPolicyMatcher,
  type LLMProvider,
} from 'openharness'
import type {
  ProviderId,
  RouteHandoffPayload,
  SubagentConfigEntry,
  SubagentExecutionResult,
  SubagentProgressEvent,
  SubagentTraceStep,
} from '../types.js'

/**
 * Assemble the isolated initial user prompt for a Subagent from the Route Agent's explicit handoff payload.
 * No conversation history from the Route Agent or sibling Subagents is ever included.
 */
export function buildSubagentHandoffPrompt(payload: RouteHandoffPayload): string {
  const sections: string[] = [`## Delegated Task\n${payload.task.trim()}`]
  if (payload.context?.trim()) {
    sections.push(`## Context from Route Agent\n${payload.context.trim()}`)
  }
  if (payload.files && payload.files.length > 0) {
    const cleanFiles = payload.files.map(f => f.trim()).filter(Boolean)
    if (cleanFiles.length > 0) {
      sections.push(`## Target Files to Inspect\n${cleanFiles.map(f => `- ${f}`).join('\n')}`)
    }
  }
  return sections.join('\n\n')
}

export interface SubagentRunnerOptions {
  readonly credentialStore?: CredentialStore
  readonly providerFactory?: (agentName: string, entry: SubagentConfigEntry, payload: RouteHandoffPayload) => LLMProvider
  readonly defaultCwd?: string
  /** Optional oh-mcp gateway base URL for bridging allowed MCP tools into subagents. */
  readonly mcpGatewayUrl?: string
  /** Optional pre-configured McpGatewayClient (overrides mcpGatewayUrl; useful for testing). */
  readonly mcpClient?: McpGatewayClient
  /** Optional progress listener for live subagent execution visibility. */
  readonly onProgress?: (event: SubagentProgressEvent) => void
  /** Optional runId override for correlating progress events. */
  readonly runId?: string
}

const DEFAULT_DANGEROUS_BASH_PATTERNS: readonly RegExp[] = [
  /\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+\/(?:\s|$)/,
  /\brm\s+-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*\s+\/(?:\s|$)/,
  /\bmkfs(?:\.[a-z0-9]+)?\b/i,
  /\bdd\s+if=/i,
  /:\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:/,
  /\b(?:shutdown|reboot|halt|poweroff)\b/i,
  /\b(?:curl|wget)\b[^\n|]*\|\s*(?:ba)?sh\b/i,
]

/** Match a tool name against a subagent's allowedTools list (supports exact names, `*`, and `prefix*` wildcards). */
export function matchesAllowedTool(toolName: string, allowedTools: readonly string[]): boolean {
  for (const pattern of allowedTools) {
    if (pattern === '*' || pattern === toolName) return true
    if (pattern.endsWith('*') && toolName.startsWith(pattern.slice(0, -1))) return true
  }
  return false
}

function needsMcpTools(allowedTools: readonly string[]): boolean {
  return allowedTools.some(p => p === '*' || p.includes('__') || p.startsWith('mcp_'))
}

function buildSubagentPolicy(entry: SubagentConfigEntry): RulePolicy {
  const deny: string[] = []
  const allow: string[] = []

  if (entry.toolPolicies) {
    for (const [tool, verdict] of Object.entries(entry.toolPolicies)) {
      // Subagents run headlessly without interactive HITL prompts, so both 'deny' and 'ask' are blocked.
      if (verdict === 'deny' || verdict === 'ask') deny.push(tool)
      else allow.push(tool)
    }
  }

  const bashPatterns: RegExp[] = [...DEFAULT_DANGEROUS_BASH_PATTERNS]
  for (const raw of entry.denyBashPatterns ?? []) {
    try {
      bashPatterns.push(new RegExp(raw, 'i'))
    } catch {
      // Ignore malformed user regex rather than crashing the subagent.
    }
  }

  const rules: Record<string, ArgPolicyMatcher> = {
    bash: args => {
      const cmd = typeof args['command'] === 'string' ? args['command'] : ''
      if (bashPatterns.some(re => re.test(cmd))) return 'deny'
      return undefined
    },
  }

  return new RulePolicy({
    allow,
    deny,
    rules,
    defaultVerdict: 'allow',
  })
}

export function resolveSubagentProvider(
  agentName: string,
  entry: SubagentConfigEntry,
  payload: RouteHandoffPayload,
  credentialStore: CredentialStore,
): LLMProvider {
  const providerId: ProviderId = entry.provider ?? payload.routeProvider?.provider ?? 'replay'
  const model = entry.model?.trim() || payload.routeProvider?.model?.trim() || ''
  const inlineKey = payload.routeProvider?.apiKey?.trim() || ''
  const baseUrl = payload.routeProvider?.baseUrl?.trim() || undefined
  const thinking = entry.thinking ?? payload.routeProvider?.thinking

  switch (providerId) {
    case 'replay':
      return new ReplayProvider([
        {
          stopReason: 'end_turn',
          content: [
            {
              type: 'text',
              text: `[Subagent ${agentName} Report]\nCompleted isolated task: "${payload.task}"${
                payload.context ? `\nVerified route context (${payload.context.length} chars).` : ''
              }${payload.files?.length ? `\nChecked files: ${payload.files.join(', ')}` : ''}`,
            },
          ],
          usage: { inputTokens: 120, outputTokens: 45 },
        },
      ])
    case 'deepseek-native': {
      const apiKey = credentialStore.resolve('deepseek', inlineKey)
      if (!apiKey) throw new Error(`Missing DeepSeek API key for subagent "${agentName}"`)
      return new DeepSeekProvider({
        apiKey,
        model: model || 'deepseek-flash',
        ...(baseUrl ? { baseUrl } : {}),
        ...(thinking !== undefined ? { thinking } : { thinking: true }),
      })
    }
    case 'anthropic': {
      const apiKey = credentialStore.resolve('anthropic', inlineKey)
      if (!apiKey) throw new Error(`Missing Anthropic API key for subagent "${agentName}"`)
      return new AnthropicProvider({
        apiKey,
        model: model || 'claude-3-7-sonnet-latest',
        ...(baseUrl ? { baseUrl } : {}),
      })
    }
    case 'deepseek':
    case 'openai':
    case 'volcengine':
    case 'qwen': {
      const apiKey = credentialStore.resolve(providerId, inlineKey)
      if (!apiKey) throw new Error(`Missing ${providerId} API key for subagent "${agentName}"`)
      const defaults: Record<typeof providerId, string> = {
        deepseek: 'deepseek-flash',
        openai: 'gpt-4o-mini',
        volcengine: 'doubao-1-5-pro-32k-250115',
        qwen: 'qwen-plus',
      }
      return new OpenAICompatibleProvider({
        vendor: providerId,
        apiKey,
        model: model || defaults[providerId],
        ...(providerId === 'deepseek' && thinking !== undefined ? { thinking } : {}),
        ...(baseUrl ? { baseUrl } : {}),
      })
    }
  }
}

/**
 * Execute a single Subagent in a fresh, isolated OpenHarness `run()` loop.
 */
export async function runIsolatedSubagent(
  agentName: string,
  entry: SubagentConfigEntry,
  payload: RouteHandoffPayload,
  options: SubagentRunnerOptions = {},
  signal?: AbortSignal,
): Promise<SubagentExecutionResult> {
  const startedAt = performance.now()
  const cwd = payload.cwd?.trim() || options.defaultCwd || process.cwd()
  const credentialStore =
    options.credentialStore ?? new CredentialStore(join(process.cwd(), '.openharness', 'credentials.json'))

  const provider = options.providerFactory
    ? options.providerFactory(agentName, entry, payload)
    : resolveSubagentProvider(agentName, entry, payload, credentialStore)

  const allowedTools = entry.allowedTools ?? ['read', 'glob', 'grep']
  const tools = new ToolRegistry()
  for (const tool of createPiTools(cwd)) {
    if (matchesAllowedTool(tool.name, allowedTools)) {
      tools.register(tool)
    }
  }

  if (needsMcpTools(allowedTools)) {
    const mcpClient =
      options.mcpClient ?? (options.mcpGatewayUrl ? new McpGatewayClient({ baseUrl: options.mcpGatewayUrl }) : undefined)
    if (mcpClient) {
      try {
        const mcpTools = await mcpClient.listTools(signal)
        for (const tool of mcpTools) {
          if (matchesAllowedTool(tool.name, allowedTools)) {
            tools.register(tool)
          }
        }
      } catch {
        // Proceed with built-in tools if oh-mcp gateway is offline.
      }
    }
  }

  const runId = options.runId ?? `subrun_${randomUUID().slice(0, 8)}`
  const emitProgress = (ev: Omit<SubagentProgressEvent, 'runId' | 'agent' | 'timestamp'> & { timestamp?: number }) => {
    options.onProgress?.({
      runId,
      agent: agentName,
      timestamp: ev.timestamp ?? Date.now(),
      ...ev,
    })
  }

  const events = new EventBus()
  let toolCalls = 0
  let inputTokens = 0
  let outputTokens = 0
  const steps: SubagentTraceStep[] = []
  events.on(ev => {
    if (ev.type === 'run/start') {
      emitProgress({ type: 'run/start', summary: payload.task.slice(0, 120), timestamp: ev.timestamp })
    } else if (ev.type === 'turn/start') {
      emitProgress({ type: 'turn/start', turn: ev.turn, timestamp: ev.timestamp })
    } else if (ev.type === 'tool/start') {
      emitProgress({ type: 'tool/start', turn: ev.turn, tool: ev.tool, timestamp: ev.timestamp })
    } else if (ev.type === 'tool/result') {
      toolCalls++
      const durationMs = Math.max(0, Math.round(ev.durationMs))
      const preview = ev.output.length > 160 ? `${ev.output.slice(0, 160)}...` : ev.output
      steps.push({
        turn: ev.turn,
        tool: ev.tool,
        durationMs,
        isError: Boolean(ev.isError),
        preview,
      })
      emitProgress({
        type: 'tool/result',
        turn: ev.turn,
        tool: ev.tool,
        durationMs,
        isError: Boolean(ev.isError),
        summary: preview,
        timestamp: ev.timestamp,
      })
    } else if (ev.type === 'tool/error') {
      const durationMs = Math.max(0, Math.round(ev.durationMs))
      steps.push({
        turn: ev.turn,
        tool: ev.tool,
        durationMs,
        isError: true,
        preview: ev.error,
      })
      emitProgress({
        type: 'tool/error',
        turn: ev.turn,
        tool: ev.tool,
        durationMs,
        isError: true,
        summary: ev.error,
        timestamp: ev.timestamp,
      })
    } else if (ev.type === 'llm/response' && ev.output.usage) {
      inputTokens += ev.output.usage.inputTokens
      outputTokens += ev.output.usage.outputTokens
    } else if (ev.type === 'run/end') {
      emitProgress({
        type: 'run/end',
        turn: ev.turns,
        durationMs: Math.max(1, Math.round(ev.durationMs ?? 0)),
        isError: ev.reason === 'failed' || ev.reason === 'max_tokens',
        summary: ev.error ?? ev.reason,
        timestamp: ev.timestamp,
      })
    }
  })

  const handoffTask = buildSubagentHandoffPrompt(payload)
  const result = await run({
    task: handoffTask,
    provider,
    tools,
    // Enforce per-subagent RulePolicy (dangerous bash guards + explicit toolPolicies) instead of bypassing policy.
    policy: buildSubagentPolicy(entry),
    mode: 'ask_for_approve',
    cwd,
    maxTurns: entry.maxTurns ?? 12,
    system: {
      basePrompt: entry.systemPrompt,
      includeRuntimeContext: true,
      runtimeContext: true,
    },
    events,
    ...(signal ? { signal } : {}),
  })

  const durationMs = Math.max(1, Math.round(performance.now() - startedAt))
  const finalTexts = result.response.content
    .filter((b): b is { type: 'text'; text: string } => b.type === 'text')
    .map(b => b.text.trim())
    .filter(Boolean)

  const body =
    finalTexts.length > 0
      ? finalTexts.join('\n\n')
      : `(Subagent "${agentName}" finished with reason: ${result.reason})`

  return {
    content: body,
    ...(result.reason === 'max_tokens' ? { isError: true } : {}),
    turns: result.turns,
    durationMs,
    toolCalls,
    inputTokens,
    outputTokens,
    ...(steps.length > 0 ? { steps } : {}),
  }
}
