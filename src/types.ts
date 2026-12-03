export type ExposureMode = 'eager' | 'lazy'
export type PolicyAction = 'allow' | 'ask' | 'deny'
export type SubagentLifecycleState = 'registered' | 'active' | 'disabled'

export type ProviderId = 'replay' | 'deepseek-native' | 'deepseek' | 'openai' | 'anthropic' | 'volcengine' | 'qwen'

export interface SubagentConfigEntry {
  readonly description: string
  readonly systemPrompt: string
  readonly mode?: ExposureMode
  readonly policy?: PolicyAction
  /** Read-only subagents set `parallel: true` so the Route Agent can fan out multiple delegations concurrently. */
  readonly parallel?: boolean
  readonly provider?: ProviderId
  readonly model?: string
  readonly thinking?: boolean
  readonly maxTurns?: number
  readonly allowedTools?: readonly string[]
  /** Optional per-tool policy overrides enforced inside the subagent run (e.g. `{ bash: 'deny' }`). */
  readonly toolPolicies?: Readonly<Record<string, PolicyAction>>
  /** Optional extra regex patterns denied for `bash` command arguments inside the subagent run. */
  readonly denyBashPatterns?: readonly string[]
}

export interface SubagentStatus extends SubagentConfigEntry {
  readonly name: string
  readonly namespacedName: string
  readonly mode: ExposureMode
  readonly policy: PolicyAction
  readonly parallel: boolean
  readonly maxTurns: number
  readonly allowedTools: readonly string[]
  readonly state: SubagentLifecycleState
  readonly enabled: boolean
  readonly runCount: number
  readonly errorCount: number
  readonly avgDurationMs: number
  readonly lastDurationMs?: number
  readonly totalTokens: number
  readonly lastError?: string
}

export interface AgentToolSchema {
  readonly name: string
  readonly agent: string
  readonly mode: ExposureMode
  readonly enabled: boolean
  readonly policy: PolicyAction
  readonly parallel: boolean
  readonly description: string
  readonly inputSchema: Record<string, unknown>
  readonly callCount: number
  readonly errorCount: number
  readonly avgLatencyMs: number
}

export interface RouteHandoffPayload {
  /** Self-contained task instruction from the Route Agent. */
  readonly task: string
  /** Explicit background context passed by the Route Agent (Subagents never share message history). */
  readonly context?: string
  /** Optional relative file paths suggested by the Route Agent. */
  readonly files?: readonly string[]
  /** Working directory for the Subagent run (defaults to Route Agent's active workspace). */
  readonly cwd?: string
  /** Fallback provider configuration inherited from the Route Agent when the Subagent does not pin its own. */
  readonly routeProvider?: {
    readonly provider?: ProviderId
    readonly model?: string
    readonly apiKey?: string
    readonly baseUrl?: string
    readonly thinking?: boolean
  }
}

export interface SubagentTraceStep {
  readonly turn: number
  readonly tool: string
  readonly durationMs: number
  readonly isError: boolean
  readonly preview: string
}

export interface SubagentProgressEvent {
  readonly runId: string
  readonly agent: string
  readonly type: 'run/start' | 'turn/start' | 'tool/start' | 'tool/result' | 'tool/error' | 'run/end'
  readonly turn?: number
  readonly tool?: string
  readonly isError?: boolean
  readonly durationMs?: number
  readonly summary?: string
  readonly timestamp: number
}

export interface ActiveSubagentRun {
  readonly runId: string
  readonly agent: string
  readonly task: string
  readonly startedAt: number
  readonly turns: number
  readonly toolCalls: number
  readonly lastTool?: string
  readonly lastEventAt: number
}

export interface SubagentExecutionResult {
  readonly content: string
  readonly isError?: boolean
  readonly turns: number
  readonly durationMs: number
  readonly toolCalls: number
  readonly inputTokens: number
  readonly outputTokens: number
  readonly steps?: readonly SubagentTraceStep[]
}

export interface AgentCallLog {
  readonly id: string
  readonly timestamp: number
  readonly client: string
  readonly agent: string
  readonly namespacedTool: string
  readonly task: string
  readonly hasContext: boolean
  readonly files: readonly string[]
  readonly turns: number
  readonly toolCalls: number
  readonly durationMs: number
  readonly isError: boolean
  readonly preview: string
  readonly steps?: readonly SubagentTraceStep[]
}

export const SUBAGENT_HANDOFF_SCHEMA: Record<string, unknown> = {
  type: 'object',
  properties: {
    task: {
      type: 'string',
      minLength: 1,
      description: 'Self-contained task instruction for the subagent.',
    },
    context: {
      type: 'string',
      description:
        'Explicit background context, constraints, and findings from the Route Agent (subagents do NOT share conversation history).',
    },
    files: {
      type: 'array',
      items: { type: 'string' },
      description: 'Optional relative file paths the subagent should inspect first.',
    },
  },
  required: ['task'],
  additionalProperties: false,
}

export function formatNamespacedAgent(name: string): string {
  return `agent__${name}`
}

export function parseNamespacedAgent(namespacedName: string): string | undefined {
  if (!namespacedName.startsWith('agent__')) return undefined
  const name = namespacedName.slice('agent__'.length).trim()
  return name || undefined
}
